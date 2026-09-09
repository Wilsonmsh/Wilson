"""用同一模态的相邻窗口均值补全缺失波形，并测试诊断结果。"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from cross_validation_summary import save_cross_validation_summary
from csv_window_dataset import CsvWindowDataset
from modal_missing import (MISSING_RATE,
                           generate_modality_masks,
                           summarize_modality_masks)
from plot_confusion_matrix import (calculate_confusion_matrix,
                                   configure_plot_style,
                                   plot_confusion_matrix)
from split_dataset import NUM_FOLDS, RANDOM_SEED, create_data_splits
from train import CLASS_NAMES, MultimodalCNN, calculate_macro_f1


def get_fold_number() -> int:
    """读取单折子进程的--fold折号。"""

    if "--fold" not in sys.argv:
        return 1
    fold_number = int(sys.argv[sys.argv.index("--fold") + 1])
    if not 1 <= fold_number <= NUM_FOLDS:
        raise ValueError(f"--fold只能是1到{NUM_FOLDS}")
    return fold_number


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FOLD_NUMBER = get_fold_number()
RUN_ALL_FOLDS = "--fold" not in sys.argv
BATCH_SIZE = 128
SAMPLING_RATE = 42_000
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "statistical_completion"
OUTPUT_DIR = OUTPUT_ROOT / f"fold_{FOLD_NUMBER}"
CHECKPOINT_PATH = (PROJECT_ROOT
                   / "outputs"
                   / "train"
                   / f"fold_{FOLD_NUMBER}"
                   / "best_multimodal_model.pth")
FEATURE_NAMES = ("标准差",
                 "均方根",
                 "峰峰值",
                 "绝对峰值",
                 "偏度",
                 "峭度",
                 "峰值因子",
                 "脉冲因子",
                 "主频",
                 "频谱重心",
                 "均方根频率",
                 "频谱熵")
FREQUENCY_BANDS = ((0, 1_000),
                   (1_000, 3_000),
                   (3_000, 6_000),
                   (6_000, 10_000),
                   (10_000, 21_000))
WAVEFORM_COMPLETION_FEATURE_NAMES = FEATURE_NAMES + ("均值",
                                                     "波形因子",
                                                     "裕度因子",
                                                     "0-1kHz能量占比",
                                                     "1-3kHz能量占比",
                                                     "3-6kHz能量占比",
                                                     "6-10kHz能量占比",
                                                     "10-21kHz能量占比")


def complete_missing_windows_with_neighbor_mean(signals: np.ndarray,
                                                modality_mask: np.ndarray,
                                                windows_per_file: int) -> np.ndarray:
    """只用同一模态、同一CSV内相邻的可用窗口补全缺失窗口。"""

    signals = np.asarray(signals, dtype=np.float32)
    modality_mask = np.asarray(modality_mask)
    if signals.ndim != 2:
        raise ValueError(f"signals应为[窗口数, 采样点]，实际为{signals.shape}")
    if modality_mask.shape != (len(signals),):
        raise ValueError(
            f"modality_mask应为[{len(signals)}]，实际为{modality_mask.shape}"
        )
    if not np.isin(modality_mask, (0, 1)).all():
        raise ValueError("modality_mask只能包含0和1")
    if windows_per_file < 1:
        raise ValueError("windows_per_file必须大于0")
    if len(signals) % windows_per_file != 0:
        raise ValueError("窗口总数必须能被windows_per_file整除")
    if not np.isfinite(signals).all():
        raise ValueError("signals包含NaN或Inf")

    completed_signals = signals.copy()
    file_count = len(signals) // windows_per_file

    for file_index in range(file_count):
        file_start = file_index * windows_per_file
        file_stop = file_start + windows_per_file
        file_mask = modality_mask[file_start:file_stop]
        missing_indices = np.flatnonzero(file_mask == 0)
        if len(missing_indices) == 0:
            continue
        if len(missing_indices) == windows_per_file:
            raise ValueError(f"第{file_index + 1}个CSV的该模态全部缺失，无法用相邻窗口补全")

        # 连续缺失视为一个区段，绝不读取区段内部的缺失真值。
        run_start = int(missing_indices[0])
        run_stop = run_start
        missing_runs = []
        for missing_index in missing_indices[1:]:
            missing_index = int(missing_index)
            if missing_index == run_stop + 1:
                run_stop = missing_index
            else:
                missing_runs.append((run_start, run_stop))
                run_start = missing_index
                run_stop = missing_index
        missing_runs.append((run_start, run_stop))

        for run_start, run_stop in missing_runs:
            previous_index = file_start + run_start - 1
            next_index = file_start + run_stop + 1
            has_previous = run_start > 0
            has_next = run_stop < windows_per_file - 1

            if has_previous and has_next:
                completed_window = (
                    signals[previous_index] + signals[next_index]
                ) / 2.0
            elif has_previous:
                # CSV最后一个窗口缺失时，只能沿用同一模态的前一窗口。
                completed_window = signals[previous_index]
            else:
                # CSV第一个窗口缺失时，只能沿用同一模态的后一窗口。
                completed_window = signals[next_index]

            global_start = file_start + run_start
            global_stop = file_start + run_stop + 1
            completed_signals[global_start:global_stop] = completed_window

    return completed_signals


def find_isolated_interior_missing_index(modality_mask: np.ndarray,
                                         windows_per_file: int) -> int:
    """找到可直接展示“前一窗口与后一窗口均值”的缺失窗口。"""

    modality_mask = np.asarray(modality_mask)
    for missing_index in np.flatnonzero(modality_mask == 0):
        missing_index = int(missing_index)
        window_index = missing_index % windows_per_file
        is_interior = 0 < window_index < windows_per_file - 1
        if (is_interior
                and modality_mask[missing_index - 1] == 1
                and modality_mask[missing_index + 1] == 1):
            return missing_index
    raise ValueError("找不到前后窗口均可用的内部缺失窗口，无法绘制均值补全示例")


def extract_statistical_features(signal: np.ndarray,
                                 include_extended_features: bool = True) -> np.ndarray:
    """为旧版复数对照实验保留12维或20维统计特征提取。"""

    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1 or len(signal) < 2:
        raise ValueError("signal必须是一维波形，且至少包含2个采样点")
    if not np.isfinite(signal).all():
        raise ValueError("signal包含NaN或Inf")

    eps = 1e-12
    mean_value = signal.mean()
    centered = signal - mean_value
    standard_deviation = np.sqrt(np.mean(centered ** 2))
    root_mean_square = np.sqrt(np.mean(signal ** 2))
    peak_to_peak = np.ptp(signal)
    absolute_peak = np.max(np.abs(signal))
    mean_absolute = np.mean(np.abs(signal))
    skewness = np.mean(centered ** 3) / (standard_deviation ** 3 + eps)
    kurtosis = np.mean(centered ** 4) / (standard_deviation ** 4 + eps)
    crest_factor = absolute_peak / (root_mean_square + eps)
    impulse_factor = absolute_peak / (mean_absolute + eps)
    shape_factor = root_mean_square / (mean_absolute + eps)
    square_root_mean = np.mean(np.sqrt(np.abs(signal)))
    clearance_factor = absolute_peak / (square_root_mean ** 2 + eps)

    # 去均值后加窗，减少窗口边界造成的频谱泄漏。
    spectrum = np.fft.rfft(centered * np.hanning(len(signal)))
    frequencies = np.fft.rfftfreq(len(signal), d=1.0 / SAMPLING_RATE)
    power = np.abs(spectrum) ** 2
    total_power = float(power.sum()) + eps
    probability = power / total_power
    dominant_frequency = frequencies[int(np.argmax(power))]
    spectral_centroid = np.sum(frequencies * power) / total_power
    rms_frequency = np.sqrt(np.sum(frequencies ** 2 * power) / total_power)
    spectral_entropy = -np.sum(probability * np.log(probability + eps))
    spectral_entropy = spectral_entropy / np.log(len(probability))

    features = [
        standard_deviation,
        root_mean_square,
        peak_to_peak,
        absolute_peak,
        skewness,
        kurtosis,
        crest_factor,
        impulse_factor,
        dominant_frequency,
        spectral_centroid,
        rms_frequency,
        spectral_entropy,
    ]
    if include_extended_features:
        band_energy_ratios = []
        for lower_frequency, upper_frequency in FREQUENCY_BANDS:
            band_mask = ((frequencies >= lower_frequency)
                         & (frequencies < upper_frequency))
            band_energy_ratios.append(power[band_mask].sum() / total_power)
        features.extend([mean_value,
                         shape_factor,
                         clearance_factor,
                         *band_energy_ratios])
    return np.asarray(features, dtype=np.float32)


def calculate_class_recall(true_labels, predicted_labels) -> list[float]:
    """计算五种状态各自的召回率。"""

    confusion = calculate_confusion_matrix(true_labels,
                                           predicted_labels,
                                           len(CLASS_NAMES))
    class_count = confusion.sum(axis=1)
    correct_count = np.diag(confusion)
    return np.divide(correct_count,
                     class_count,
                     out=np.zeros(len(CLASS_NAMES), dtype=np.float64),
                     where=class_count > 0).tolist()


def plot_statistical_completion_comparison(vibration_comparison,
                                           acoustic_comparison,
                                           comparison_metrics,
                                           waveform_output_path,
                                           metrics_output_path):
    """分别绘制三种状态的波形图和诊断指标图。"""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configure_plot_style()
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei",
                                       "SimHei",
                                       "Arial",
                                       "DejaVu Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.spines.top"] = False

    complete_color = "#F2C94C"
    zero_color = "#9E9E9E"
    completed_color = "#3775BA"
    colors = (complete_color, zero_color, completed_color)
    labels = ("原始完整数据", "0值补全", "同模态邻窗均值补全")
    display_points = 1_000
    x_axis = np.arange(display_points)

    waveform_figure, waveform_axes = plt.subplots(2, 1, figsize=(10, 5.8))
    waveform_comparisons = (vibration_comparison, acoustic_comparison)
    waveform_titles = ("a  振动模态缺失后的三种波形对比",
                       "b  声学模态缺失后的三种波形对比")
    waveform_ylabels = ("振动幅值", "声学幅值")

    for axis, comparison, title, ylabel in zip(waveform_axes,
                                                waveform_comparisons,
                                                waveform_titles,
                                                waveform_ylabels):
        axis.plot(x_axis,
                  comparison["complete"][:display_points],
                  color=complete_color,
                  linewidth=1.2,
                  label=labels[0])
        axis.plot(x_axis,
                  comparison["zero"][:display_points],
                  color=zero_color,
                  linewidth=1.5,
                  linestyle="--",
                  label=labels[1])
        axis.plot(x_axis,
                  comparison["completed"][:display_points],
                  color=completed_color,
                  linewidth=1.1,
                  alpha=0.90,
                  label=labels[2])
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.18)

    waveform_axes[1].set_xlabel("窗口内采样点")
    handles, legend_labels = waveform_axes[0].get_legend_handles_labels()
    waveform_figure.legend(handles,
                           legend_labels,
                           loc="upper center",
                           bbox_to_anchor=(0.5, 0.98),
                           ncol=3,
                           frameon=False)
    waveform_figure.suptitle("同模态邻窗均值补全波形对比",
                             y=1.03,
                             fontweight="bold")
    waveform_figure.tight_layout(rect=(0, 0, 1, 0.92), h_pad=1.5)

    waveform_output_path = waveform_output_path.resolve()
    waveform_output_path.parent.mkdir(parents=True, exist_ok=True)
    waveform_figure.savefig(waveform_output_path,
                            dpi=300,
                            bbox_inches="tight")
    waveform_svg_path = waveform_output_path.with_suffix(".svg")
    waveform_figure.savefig(waveform_svg_path, bbox_inches="tight")
    plt.close(waveform_figure)

    metrics_figure, metrics_axis = plt.subplots(figsize=(7.2, 4.2))
    metric_names = ("Accuracy", "Macro-F1")
    method_names = ("complete", "zero_missing", "statistical_completed")
    x_positions = np.arange(len(metric_names))
    bar_width = 0.24

    for method_index, (method_name, label, color) in enumerate(zip(method_names,
                                                                   labels,
                                                                   colors)):
        metric_values = [comparison_metrics[method_name]["accuracy"],
                         comparison_metrics[method_name]["macro_f1"]]
        bar_positions = x_positions + (method_index - 1) * bar_width
        bars = metrics_axis.bar(bar_positions,
                                metric_values,
                                width=bar_width,
                                color=color,
                                edgecolor="white",
                                linewidth=0.8,
                                label=label)
        metrics_axis.bar_label(bars,
                               labels=[f"{value:.1%}" for value in metric_values],
                               padding=2,
                               fontsize=9)

    metrics_axis.set_title("三种数据状态的诊断结果", fontweight="bold")
    metrics_axis.set_xticks(x_positions, labels=metric_names)
    metrics_axis.set_ylabel("测试集得分")
    metrics_axis.set_ylim(0.0, 1.08)
    metrics_axis.grid(axis="y", alpha=0.18)
    metrics_axis.legend(loc="center left",
                        bbox_to_anchor=(1.01, 0.5),
                        ncol=1,
                        frameon=False)
    metrics_figure.tight_layout()

    metrics_output_path = metrics_output_path.resolve()
    metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_figure.savefig(metrics_output_path,
                           dpi=300,
                           bbox_inches="tight")
    metrics_svg_path = metrics_output_path.with_suffix(".svg")
    metrics_figure.savefig(metrics_svg_path, bbox_inches="tight")
    plt.close(metrics_figure)
    return (waveform_output_path,
            waveform_svg_path,
            metrics_output_path,
            metrics_svg_path)


def run_all_folds() -> None:
    """依次运行五折，并保存五折综合结果和图片。"""

    for fold_number in range(1, NUM_FOLDS + 1):
        print(f"\n开始运行第{fold_number}/{NUM_FOLDS}折")
        subprocess.run([sys.executable,
                        str(Path(__file__).resolve()),
                        "--fold",
                        str(fold_number)],
                       cwd=PROJECT_ROOT,
                       check=True)

    result_paths = [(OUTPUT_ROOT
                     / f"fold_{fold_number}"
                     / "statistical_completion_results.json")
                    for fold_number in range(1, NUM_FOLDS + 1)]
    summary_path = save_cross_validation_summary(result_paths=result_paths,
                                                 result_names=("complete",
                                                               "zero_missing",
                                                               "statistical_completed"),
                                                 output_path=OUTPUT_ROOT / "cross_validation_summary.json")
    print(f"五折综合结果已保存：{summary_path}")
    print(f"五折综合图已保存：{summary_path.with_suffix('.png')}")


if __name__ == "__main__" and RUN_ALL_FOLDS:
    run_all_folds()


if __name__ == "__main__" and not RUN_ALL_FOLDS:
    # 一、准备测试集和固定缺失掩码。
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    split_dir = PROJECT_ROOT / "splits" / f"fold_{FOLD_NUMBER}"
    _, _, test_files = create_data_splits(output_dir=split_dir,
                                          seed=RANDOM_SEED,
                                          fold_index=FOLD_NUMBER - 1)

    test_dataset = CsvWindowDataset(test_files,
                                    normalize=False,
                                    max_cached_files=1)
    test_dataloader = DataLoader(test_dataset,
                                 batch_size=BATCH_SIZE,
                                 shuffle=False)

    print(f"当前运行第{FOLD_NUMBER}/{NUM_FOLDS}折")
    print(f"测试窗口数：{len(test_dataset)}")

    test_masks = generate_modality_masks(len(test_dataset),
                                         missing_rate=MISSING_RATE,
                                         seed=RANDOM_SEED + 2)

    # 二、一次读取完整测试波形；每个模态只使用自己的时间邻窗。
    print("1/4 使用同一模态的前后窗口均值补全缺失窗口……")
    window_size = test_dataset.window_size
    vibration_signals = np.empty((len(test_dataset), window_size),
                                 dtype=np.float32)
    acoustic_signals = np.empty((len(test_dataset), window_size),
                                dtype=np.float32)
    for sample_index in range(len(test_dataset)):
        sample = test_dataset[sample_index]
        vibration_signals[sample_index] = sample["vibration"].numpy()
        acoustic_signals[sample_index] = sample["acoustic"].numpy()

    completed_vibration_signals = complete_missing_windows_with_neighbor_mean(
        vibration_signals,
        test_masks[:, 0],
        test_dataset.windows_per_file,
    )
    completed_acoustic_signals = complete_missing_windows_with_neighbor_mean(
        acoustic_signals,
        test_masks[:, 1],
        test_dataset.windows_per_file,
    )

    # 三、加载完整数据训练出的冻结诊断模型。
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"找不到完整模态模型：{CHECKPOINT_PATH}\n"
                                "请先直接运行src/train.py。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    diagnosis_model = MultimodalCNN(num_classes=len(CLASS_NAMES)).to(device)
    diagnosis_weights = torch.load(CHECKPOINT_PATH,
                                   map_location=device,
                                   weights_only=True)
    diagnosis_model.load_state_dict(diagnosis_weights)
    diagnosis_model.eval()
    loss_function = nn.CrossEntropyLoss(reduction="sum").to(device)

    # 四、使用完整诊断模型测试完整模态数据。
    print("2/4 使用完整模型测试完整数据……")
    complete_test_loss = 0.0
    complete_test_accuracy = 0
    complete_true_labels = []
    complete_predicted_labels = []

    with torch.no_grad():
        for data in test_dataloader:
            vibration_inputs = data["vibration"].to(device)
            acoustic_inputs = data["acoustic"].to(device)
            labels = data["label"].to(device)

            outputs = diagnosis_model(vibration_inputs, acoustic_inputs)
            loss = loss_function(outputs, labels)
            predictions = outputs.argmax(dim=1)
            complete_test_loss += loss.item()
            complete_test_accuracy += (predictions == labels).sum().item()
            complete_true_labels.extend(labels.cpu().tolist())
            complete_predicted_labels.extend(predictions.cpu().tolist())

    complete = {
        "loss": complete_test_loss / len(test_dataset),
        "accuracy": complete_test_accuracy / len(test_dataset),
        "macro_f1": calculate_macro_f1(complete_true_labels,
                                        complete_predicted_labels),
        "class_recall": calculate_class_recall(complete_true_labels,
                                                complete_predicted_labels),
        "sample_count": len(test_dataset),
    }

    # 五、使用同一个诊断模型测试整模态0值补全数据。
    print("3/4 使用同一模型测试0值缺失数据……")
    zero_test_loss = 0.0
    zero_test_accuracy = 0
    zero_true_labels = []
    zero_predicted_labels = []
    sample_offset = 0

    with torch.no_grad():
        for data in test_dataloader:
            vibration_inputs = data["vibration"].to(device)
            acoustic_inputs = data["acoustic"].to(device)
            labels = data["label"].to(device)
            batch_size = len(labels)
            batch_mask_values = test_masks[sample_offset : sample_offset + batch_size]
            batch_masks = torch.from_numpy(batch_mask_values).to(device=device,
                                                                 dtype=vibration_inputs.dtype)

            vibration_inputs = vibration_inputs * batch_masks[:, 0:1]
            acoustic_inputs = acoustic_inputs * batch_masks[:, 1:2]
            outputs = diagnosis_model(vibration_inputs, acoustic_inputs)
            loss = loss_function(outputs, labels)
            predictions = outputs.argmax(dim=1)
            zero_test_loss += loss.item()
            zero_test_accuracy += (predictions == labels).sum().item()
            zero_true_labels.extend(labels.cpu().tolist())
            zero_predicted_labels.extend(predictions.cpu().tolist())
            sample_offset += batch_size

    zero_missing = {
        "loss": zero_test_loss / len(test_dataset),
        "accuracy": zero_test_accuracy / len(test_dataset),
        "macro_f1": calculate_macro_f1(zero_true_labels,
                                        zero_predicted_labels),
        "class_recall": calculate_class_recall(zero_true_labels,
                                                zero_predicted_labels),
        "sample_count": len(test_dataset),
    }

    # 六、只在缺失模态处写入同模态邻窗均值，再进行诊断测试。
    print("4/4 使用同一模型测试同模态邻窗均值补全数据……")
    completed_test_loss = 0.0
    completed_test_accuracy = 0
    completed_true_labels = []
    completed_predicted_labels = []
    sample_offset = 0

    vibration_comparison_index = find_isolated_interior_missing_index(
        test_masks[:, 0],
        test_dataset.windows_per_file,
    )
    acoustic_comparison_index = find_isolated_interior_missing_index(
        test_masks[:, 1],
        test_dataset.windows_per_file,
    )
    vibration_comparison = {
        "complete": vibration_signals[vibration_comparison_index].copy(),
        "zero": np.zeros(window_size, dtype=np.float32),
        "completed": completed_vibration_signals[vibration_comparison_index].copy(),
    }
    acoustic_comparison = {
        "complete": acoustic_signals[acoustic_comparison_index].copy(),
        "zero": np.zeros(window_size, dtype=np.float32),
        "completed": completed_acoustic_signals[acoustic_comparison_index].copy(),
    }

    with torch.no_grad():
        for data in test_dataloader:
            vibration_inputs = data["vibration"].clone()
            acoustic_inputs = data["acoustic"].clone()
            labels = data["label"].to(device)
            batch_size = len(labels)
            batch_mask_values = test_masks[sample_offset : sample_offset + batch_size]

            batch_stop = sample_offset + batch_size
            completed_vibration_batch = torch.from_numpy(
                completed_vibration_signals[sample_offset:batch_stop]
            )
            completed_acoustic_batch = torch.from_numpy(
                completed_acoustic_signals[sample_offset:batch_stop]
            )
            vibration_missing = torch.from_numpy(batch_mask_values[:, 0] == 0)
            acoustic_missing = torch.from_numpy(batch_mask_values[:, 1] == 0)
            vibration_inputs[vibration_missing] = completed_vibration_batch[vibration_missing]
            acoustic_inputs[acoustic_missing] = completed_acoustic_batch[acoustic_missing]

            vibration_inputs = vibration_inputs.to(device)
            acoustic_inputs = acoustic_inputs.to(device)
            outputs = diagnosis_model(vibration_inputs, acoustic_inputs)
            loss = loss_function(outputs, labels)
            predictions = outputs.argmax(dim=1)
            completed_test_loss += loss.item()
            completed_test_accuracy += (predictions == labels).sum().item()
            completed_true_labels.extend(labels.cpu().tolist())
            completed_predicted_labels.extend(predictions.cpu().tolist())
            sample_offset += batch_size

    completed = {
        "loss": completed_test_loss / len(test_dataset),
        "accuracy": completed_test_accuracy / len(test_dataset),
        "macro_f1": calculate_macro_f1(completed_true_labels,
                                        completed_predicted_labels),
        "class_recall": calculate_class_recall(completed_true_labels,
                                                completed_predicted_labels),
        "sample_count": len(test_dataset),
    }

    # 七、保存三种状态的波形、指标对比图和绘图源数据。
    comparison_metrics = {
        "complete": complete,
        "zero_missing": zero_missing,
        "statistical_completed": completed,
    }
    comparison_source_path = OUTPUT_DIR / "statistical_completion_comparison_source.npz"
    np.savez_compressed(comparison_source_path,
                        vibration_complete=vibration_comparison["complete"],
                        vibration_zero=vibration_comparison["zero"],
                        vibration_completed=vibration_comparison["completed"],
                        acoustic_complete=acoustic_comparison["complete"],
                        acoustic_zero=acoustic_comparison["zero"],
                        acoustic_completed=acoustic_comparison["completed"],
                        vibration_sample_index=vibration_comparison_index,
                        acoustic_sample_index=acoustic_comparison_index)
    comparison_paths = plot_statistical_completion_comparison(vibration_comparison,
                                                               acoustic_comparison,
                                                               comparison_metrics,
                                                               OUTPUT_DIR / "statistical_completion_comparison.png",
                                                               OUTPUT_DIR / "statistical_completion_metrics.png")
    (waveform_figure_path,
     waveform_svg_path,
     metrics_figure_path,
     metrics_svg_path) = comparison_paths

    # 八、保存本折数值结果、混淆矩阵和五折汇总所需文件。
    results = {
        "method": "同一模态相邻可用窗口均值补全",
        "completion_input": "仅使用待补全模态在同一CSV内的时间邻窗",
        "uses_other_modality_for_completion": False,
        "isolated_missing_policy": "前一窗口与后一窗口逐点取均值",
        "consecutive_missing_policy": "连续缺失区段使用两侧最近可用窗口均值",
        "boundary_missing_policy": "CSV首尾缺失时复制唯一一侧的可用邻窗",
        "fold_number": FOLD_NUMBER,
        "num_folds": NUM_FOLDS,
        "missing_rate": MISSING_RATE,
        "random_seed": RANDOM_SEED,
        "split_seed": RANDOM_SEED,
        "split_dir": str(split_dir.resolve()),
        "class_names": list(CLASS_NAMES),
        "checkpoint": str(CHECKPOINT_PATH.resolve()),
        "mask_statistics": summarize_modality_masks(test_masks),
        "comparison_sample_indices": {
            "vibration_missing": vibration_comparison_index,
            "acoustic_missing": acoustic_comparison_index,
        },
        "comparison_source": str(comparison_source_path.resolve()),
        "waveform_comparison_png": str(waveform_figure_path),
        "waveform_comparison_svg": str(waveform_svg_path),
        "metrics_comparison_png": str(metrics_figure_path),
        "metrics_comparison_svg": str(metrics_svg_path),
        "complete": complete,
        "zero_missing": zero_missing,
        "statistical_completed": completed,
        "improvement_over_zero": {
            "accuracy": completed["accuracy"] - zero_missing["accuracy"],
            "macro_f1": completed["macro_f1"] - zero_missing["macro_f1"],
        },
    }
    result_path = OUTPUT_DIR / "statistical_completion_results.json"
    result_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")

    plot_confusion_matrix(complete_true_labels,
                          complete_predicted_labels,
                          title="完整模态测试集混淆矩阵",
                          output_path=OUTPUT_DIR / "complete_confusion_matrix.png")
    plot_confusion_matrix(zero_true_labels,
                          zero_predicted_labels,
                          title=f"{MISSING_RATE:.0%}模态缺失（0值）混淆矩阵",
                          output_path=OUTPUT_DIR / "zero_missing_confusion_matrix.png")
    plot_confusion_matrix(completed_true_labels,
                          completed_predicted_labels,
                          title=f"{MISSING_RATE:.0%}模态缺失（邻窗均值补全）混淆矩阵",
                          output_path=OUTPUT_DIR / "statistical_completed_confusion_matrix.png")

    print(f"完整模态Accuracy：{complete['accuracy']:.2%}")
    print(f"0值缺失Accuracy：{zero_missing['accuracy']:.2%}")
    print(f"邻窗均值补全Accuracy：{completed['accuracy']:.2%}")
    print(f"三种波形对比图已保存：{waveform_figure_path}")
    print(f"三种诊断指标图已保存：{metrics_figure_path}")
    print(f"结果已保存：{result_path}")
