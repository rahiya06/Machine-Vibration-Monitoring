import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import kurtosis
from scipy.io import loadmat

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class VibrationMonitor:
    def __init__(self, root):
        self.root = root
        self.root.title("Machine Vibration Monitoring and Fault Detection Using Python")
        self.root.geometry("1600x950")
        self.root.minsize(1300, 800)

        self.test_data = None
        self.baseline_data = None
        self.test_file = ""
        self.baseline_file = ""

        self._style()
        self._build_interface()

    def _style(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        # One consistent visual system: deep navy, teal, and a restrained coral accent.
        bg = "#F3F6FA"
        surface = "#FFFFFF"
        ink = "#172B4D"
        muted = "#66758A"
        border = "#DCE4EE"
        teal = "#167D8D"
        teal_hover = "#116675"

        self.root.configure(bg=bg)
        style.configure("TFrame", background=bg)
        style.configure("TLabel", background=bg, foreground=ink,
                        font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI", 23, "bold"),
                        foreground=ink, background=bg)
        style.configure("Subtitle.TLabel", font=("Segoe UI", 11),
                        foreground=muted, background=bg)
        style.configure("Section.TLabelframe", background=surface,
                        bordercolor=border, relief="solid", borderwidth=1)
        style.configure("Section.TLabelframe.Label",
                        font=("Segoe UI", 11, "bold"),
                        foreground=ink, background=bg)
        style.configure("TButton", padding=(11, 8),
                        font=("Segoe UI", 10, "bold"),
                        background="#E8EEF5", foreground=ink,
                        bordercolor=border)
        style.map("TButton",
                  background=[("active", "#DCE7F1"), ("pressed", "#D2DFEB")],
                  foreground=[("disabled", "#9AA6B2")])
        style.configure("Action.TButton", font=("Segoe UI", 10, "bold"),
                        padding=(12, 9), background=teal,
                        foreground="#FFFFFF", bordercolor=teal)
        style.map("Action.TButton",
                  background=[("active", teal_hover), ("pressed", teal_hover)],
                  foreground=[("active", "#FFFFFF")])
        style.configure("TEntry", padding=6, fieldbackground=surface,
                        foreground=ink, bordercolor=border)
        style.configure("TCombobox", padding=6, fieldbackground=surface,
                        foreground=ink, bordercolor=border,
                        arrowcolor=teal)
        style.map("TCombobox", fieldbackground=[("readonly", surface)],
                  foreground=[("readonly", ink)])
        style.configure("Treeview", rowheight=36,
                        font=("Segoe UI", 10), background=surface,
                        fieldbackground=surface, foreground=ink,
                        bordercolor=border)
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"),
                        padding=(8, 10), background="#EAF0F6",
                        foreground=ink, relief="flat")
        style.map("Treeview.Heading",
                  background=[("active", "#DDE7F0")])
        style.configure("Vertical.TScrollbar", background="#E8EEF5",
                        troughcolor=bg, bordercolor=bg, arrowcolor=muted)

    def _build_interface(self):
        # Upload controls stay together at the top; analysis settings sit beside results.
        self.root.configure(bg="#F3F6FA")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(2, weight=1)

        header = ttk.Frame(self.root, padding=(20, 14, 20, 10))
        header.grid(row=0, column=0, sticky="ew")
        ttk.Label(header, text="Machine Vibration Monitoring & Fault Detection",
                  style="Title.TLabel").pack(anchor="w")
        ttk.Label(header, text="Signals and Systems based machine condition analysis",
                  style="Subtitle.TLabel").pack(anchor="w", pady=(4, 0))

        inputs = ttk.LabelFrame(self.root, text="  1. Upload Vibration Data  ",
                                style="Section.TLabelframe", padding=12)
        inputs.grid(row=1, column=0, sticky="ew", padx=18, pady=(4, 10))
        for col in range(3):
            inputs.columnconfigure(col, weight=1, uniform="upload")

        ttk.Button(inputs, text="Upload NORMAL reference CSV / MAT",
                   command=self.upload_baseline).grid(row=0, column=0, padx=6, pady=5, sticky="ew")
        ttk.Button(inputs, text="Upload MACHINE TO TEST CSV / MAT",
                   command=self.upload_test).grid(row=0, column=1, padx=6, pady=5, sticky="ew")
        ttk.Button(inputs, text="Generate Demo Data",
                   command=self.generate_demo).grid(row=0, column=2, padx=6, pady=5, sticky="ew")

        self.base_label = ttk.Label(inputs, text="Normal file: Not selected", wraplength=420)
        self.base_label.grid(row=1, column=0, sticky="w", padx=8, pady=(6, 3))
        self.test_label = ttk.Label(inputs, text="Test file: Not selected", wraplength=420)
        self.test_label.grid(row=1, column=1, sticky="w", padx=8, pady=(6, 3))
        ttk.Label(inputs, text="Normal signal column").grid(row=2, column=0, sticky="w", padx=8, pady=(5, 2))
        ttk.Label(inputs, text="Test signal column").grid(row=2, column=1, sticky="w", padx=8, pady=(5, 2))
        self.base_column = ttk.Combobox(inputs, state="readonly")
        self.base_column.grid(row=3, column=0, sticky="ew", padx=8, pady=(0, 5))
        self.test_column = ttk.Combobox(inputs, state="readonly")
        self.test_column.grid(row=3, column=1, sticky="ew", padx=8, pady=(0, 5))

        analyse_btn = ttk.Button(inputs, text="ANALYSE", style="Action.TButton", command=self.analyse)
        analyse_btn.grid(row=4, column=0, columnspan=3, padx=6, pady=(8, 3), sticky="ew")

        dashboard = ttk.Frame(self.root, padding=(18, 0, 18, 16))
        dashboard.grid(row=2, column=0, sticky="nsew")
        dashboard.columnconfigure(0, weight=3, uniform="dashboard")
        dashboard.columnconfigure(1, weight=2, uniform="dashboard")
        dashboard.rowconfigure(0, weight=1)

        graph_frame = ttk.LabelFrame(dashboard, text="  2. Waveform Comparison  ",
                                     style="Section.TLabelframe", padding=10)
        graph_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        graph_frame.columnconfigure(0, weight=1)
        graph_frame.rowconfigure(0, weight=1)

        self.figure, self.axes = plt.subplots(2, 2, figsize=(10, 7.5), dpi=105)
        self.figure.patch.set_facecolor("#FFFFFF")
        self.figure.subplots_adjust(hspace=0.48, wspace=0.30, left=0.09,
                                    right=0.98, top=0.93, bottom=0.10)
        self.canvas = FigureCanvasTkAgg(self.figure, master=graph_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self._empty_graphs()

        results = ttk.Frame(dashboard)
        results.grid(row=0, column=1, sticky="nsew")
        results.columnconfigure(0, weight=1)
        results.rowconfigure(0, weight=3)
        results.rowconfigure(2, weight=2)

        # Give the machine-condition message more room and stronger visual emphasis.
        result_frame = ttk.LabelFrame(results, text="  3. Machine Condition  ",
                                      style="Section.TLabelframe", padding=14)
        result_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 9))
        result_frame.columnconfigure(0, weight=1)
        result_frame.rowconfigure(1, weight=1)
        self.status_label = tk.Label(
            result_frame, text="WAITING FOR ANALYSIS",
            font=("Segoe UI", 16, "bold"), bg="#E8EEF5", fg="#34445B",
            padx=14, pady=20, wraplength=500, justify="center"
        )
        self.status_label.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self.explanation_label = ttk.Label(
            result_frame,
            text="Upload a normal reference file and the machine signal to be checked.",
            font=("Segoe UI", 11), wraplength=500, justify="left", foreground="#66758A"
        )
        self.explanation_label.grid(row=1, column=0, sticky="nsew", pady=(2, 4))

        settings_frame = ttk.LabelFrame(results, text="  Signal Settings  ",
                                       style="Section.TLabelframe", padding=(10, 7))
        settings_frame.grid(row=1, column=0, sticky="ew", pady=(0, 9))
        settings_frame.columnconfigure(1, weight=1)
        settings_frame.columnconfigure(3, weight=1)
        ttk.Label(settings_frame, text="Sampling frequency (Hz)").grid(
            row=0, column=0, sticky="w", padx=(3, 6), pady=4)
        self.fs_entry = ttk.Entry(settings_frame, width=9)
        self.fs_entry.insert(0, "1000")
        self.fs_entry.grid(row=0, column=1, sticky="ew", padx=(0, 12), pady=4)
        ttk.Label(settings_frame, text="Low-pass cutoff (Hz)").grid(
            row=0, column=2, sticky="w", padx=(3, 6), pady=4)
        self.cutoff_entry = ttk.Entry(settings_frame, width=9)
        self.cutoff_entry.insert(0, "200")
        self.cutoff_entry.grid(row=0, column=3, sticky="ew", padx=(0, 3), pady=4)
        ttk.Label(
            settings_frame,
            text=("Use the actual sampling rate for BOTH files; both are assumed to use the same rate. "
                  "Detection limits are heuristic screening thresholds, not validated universal fault limits."),
            foreground="#66758A", wraplength=480, justify="left"
        ).grid(row=1, column=0, columnspan=4, sticky="w", padx=3, pady=(3, 1))

        metrics_frame = ttk.LabelFrame(results, text="  Feature Comparison  ",
                                       style="Section.TLabelframe", padding=8)
        metrics_frame.grid(row=2, column=0, sticky="nsew")
        metrics_frame.rowconfigure(0, weight=1)
        metrics_frame.columnconfigure(0, weight=1)
        columns = ("parameter", "baseline", "test", "change")
        self.metrics = ttk.Treeview(metrics_frame, columns=columns, show="headings", height=6)
        self.metrics.heading("parameter", text="Feature")
        self.metrics.heading("baseline", text="Normal")
        self.metrics.heading("test", text="Test")
        self.metrics.heading("change", text="Change")
        self.metrics.column("parameter", width=145, anchor="w", stretch=True)
        self.metrics.column("baseline", width=95, anchor="center", stretch=True)
        self.metrics.column("test", width=95, anchor="center", stretch=True)
        self.metrics.column("change", width=90, anchor="center", stretch=True)
        self.metrics.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(metrics_frame, orient="vertical", command=self.metrics.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.metrics.configure(yscrollcommand=scrollbar.set)
        self.metrics.tag_configure("even", background="#FFFFFF")
        self.metrics.tag_configure("odd", background="#F1F5F9")

    def _empty_graphs(self):
        titles = (
            ("NORMAL • TIME DOMAIN", "NORMAL • FREQUENCY DOMAIN"),
            ("TEST MACHINE • TIME DOMAIN", "TEST MACHINE • FREQUENCY DOMAIN")
        )
        for row in range(2):
            for col in range(2):
                ax = self.axes[row, col]
                ax.clear()
                ax.set_title(titles[row][col], fontsize=10, fontweight="bold",
                             color="#172B4D", pad=9)
                ax.set_facecolor("#F7F9FC")
                ax.grid(True, alpha=0.28, color="#B8C6D6", linewidth=0.7)
                ax.tick_params(labelsize=9, colors="#66758A")
                for spine in ax.spines.values():
                    spine.set_color("#DCE4EE")
                    spine.set_linewidth(0.8)
        self.axes[0, 0].set_xlabel("Time (seconds)")
        self.axes[0, 0].set_ylabel("Amplitude")
        self.axes[1, 0].set_xlabel("Time (seconds)")
        self.axes[1, 0].set_ylabel("Amplitude")
        self.axes[0, 1].set_xlabel("Frequency (Hz)")
        self.axes[0, 1].set_ylabel("Magnitude")
        self.axes[1, 1].set_xlabel("Frequency (Hz)")
        self.axes[1, 1].set_ylabel("Magnitude")
        self.canvas.draw_idle()

    def _read_signal_file(self):
        path = filedialog.askopenfilename(
            title="Select vibration data file",
            filetypes=[
                ("MATLAB MAT files", "*.mat"),
                ("CSV files", "*.csv"),
                ("All files", "*.*")
            ]
        )
        if not path:
            return None, None

        try:
            extension = Path(path).suffix.lower()

            if extension == ".csv":
                df = pd.read_csv(path)

            elif extension == ".mat":
                # Load MATLAB data and turn numeric variables into selectable
                # signal columns. MATLAB metadata entries are ignored.
                mat_data = loadmat(path, squeeze_me=True, struct_as_record=False)
                signal_columns = {}

                for variable_name, variable_value in mat_data.items():
                    if variable_name.startswith("__"):
                        continue

                    array = np.asarray(variable_value)

                    # Ignore non-numeric variables and empty values.
                    if not np.issubdtype(array.dtype, np.number) or array.size == 0:
                        continue

                    if array.ndim == 0:
                        # A scalar is not a useful vibration waveform.
                        continue
                    elif array.ndim == 1:
                        signal_columns[variable_name] = array
                    elif array.ndim == 2:
                        # Treat each column of a matrix as an individual signal.
                        # Row/column vectors are flattened into one signal.
                        if 1 in array.shape:
                            signal_columns[variable_name] = array.reshape(-1)
                        else:
                            for column_index in range(array.shape[1]):
                                signal_columns[
                                    f"{variable_name}_column_{column_index + 1}"
                                ] = array[:, column_index]
                    else:
                        # Higher-dimensional arrays have ambiguous channel/time
                        # axes, so do not flatten them into a misleading waveform.
                        continue

                if not signal_columns:
                    raise ValueError(
                        "The MAT file does not contain any usable numeric "
                        "signal arrays. Please check the variables saved in it."
                    )

                df = pd.DataFrame({
                    name: pd.Series(values).reset_index(drop=True)
                    for name, values in signal_columns.items()
                })

            else:
                raise ValueError("Please select a CSV or MATLAB MAT file.")

            numeric = df.select_dtypes(include=np.number).columns.tolist()
            if not numeric:
                raise ValueError(
                    "The selected file does not contain any numeric signal columns."
                )
            return df, path

        except NotImplementedError:
            messagebox.showerror(
                "MAT file error",
                "This appears to be a MATLAB v7.3 MAT file. "
                "This version of the dashboard currently supports standard "
                "MAT files. Please save it in MATLAB using the -v7 format "
                "or convert it to CSV."
            )
            return None, None
        except Exception as exc:
            messagebox.showerror("Data file error", str(exc))
            return None, None

    def upload_test(self):
        df, path = self._read_signal_file()
        if df is not None:
            self.test_data, self.test_file = df, path
            cols = df.select_dtypes(include=np.number).columns.tolist()
            self.test_column["values"] = cols
            self.test_column.current(0)
            self.test_label.config(text=f"Test data: {Path(path).name}")

    def upload_baseline(self):
        df, path = self._read_signal_file()
        if df is not None:
            self.baseline_data, self.baseline_file = df, path
            cols = df.select_dtypes(include=np.number).columns.tolist()
            self.base_column["values"] = cols
            self.base_column.current(0)
            self.base_label.config(text=f"Normal baseline: {Path(path).name}")

    def generate_demo(self):
        fs = 1000
        duration = 10
        t = np.arange(0, duration, 1 / fs)
        rng = np.random.default_rng()
        normal = (0.7 * np.sin(2 * np.pi * 30 * t)
                  + 0.2 * np.sin(2 * np.pi * 60 * t)
                  + rng.normal(0, 0.05, len(t)))
        abnormal = (0.7 * np.sin(2 * np.pi * 30 * t)
                    + 0.2 * np.sin(2 * np.pi * 60 * t)
                    + 0.9 * np.sin(2 * np.pi * 120 * t)
                    + rng.normal(0, 0.08, len(t)))
        normal_path = Path.cwd() / "normal_baseline_demo.csv"
        abnormal_path = Path.cwd() / "abnormal_test_demo.csv"
        pd.DataFrame({"vibration": normal}).to_csv(normal_path, index=False)
        pd.DataFrame({"vibration": abnormal}).to_csv(abnormal_path, index=False)
        messagebox.showinfo(
            "Demo data created",
            f"Created these files:\n\n{normal_path}\n{abnormal_path}\n\n"
            "Upload abnormal_test_demo.csv as test data and "
            "normal_baseline_demo.csv as the normal baseline."
        )

    def process_signal(self, signal, fs, cutoff):
        try:
            fs = float(fs)
            cutoff = float(cutoff)
        except (TypeError, ValueError):
            raise ValueError("Sampling frequency and cutoff must be valid numbers.")

        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("Sampling frequency must be a finite positive number.")
        if not np.isfinite(cutoff) or not 0 < cutoff < fs / 2:
            raise ValueError(
                "Cutoff frequency must be finite, greater than 0, and less than "
                "half the sampling frequency (Nyquist frequency)."
            )

        signal = np.asarray(signal, dtype=float)
        if signal.ndim != 1:
            raise ValueError("Select one one-dimensional signal column at a time.")
        if signal.size == 0:
            raise ValueError("The selected signal column is empty.")
        if not np.all(np.isfinite(signal)):
            raise ValueError(
                "The selected signal contains missing or non-finite samples. "
                "Clean or interpolate these values before analysis; samples are "
                "not silently removed because that would alter the sampling timeline."
            )
        if len(signal) < 16:
            raise ValueError("At least 16 valid, equally spaced samples are required.")

        signal = signal - np.mean(signal)
        sos = butter(4, cutoff, btype="lowpass", fs=fs, output="sos")
        try:
            filtered = sosfiltfilt(sos, signal)
        except ValueError as exc:
            raise ValueError(
                "The signal is too short for zero-phase filtering with the selected "
                "filter. Provide a longer signal."
            ) from exc
        return signal, filtered

    def extract_features(self, signal, fs):
        rms = float(np.sqrt(np.mean(signal ** 2)))
        peak = float(np.max(np.abs(signal)))
        crest = float(peak / rms) if rms > 0 else 0.0
        kurt = float(kurtosis(signal, fisher=False)) if np.std(signal) > 0 else 0.0
        n = len(signal)
        fft_values = np.fft.rfft(signal)
        frequencies = np.fft.rfftfreq(n, d=1 / fs)
        # Correct one-sided amplitude spectrum:
        # double positive-frequency bins, except DC and (for even n) Nyquist.
        magnitude = np.abs(fft_values) / n
        if n % 2 == 0:
            if len(magnitude) > 2:
                magnitude[1:-1] *= 2
        elif len(magnitude) > 1:
            magnitude[1:] *= 2

        if len(magnitude) > 1:
            magnitude[0] = 0  # Ignore the DC component for vibration comparison.
            dominant_index = int(np.argmax(magnitude))
            dominant_frequency = float(frequencies[dominant_index])
        else:
            dominant_frequency = 0.0
        return {
            "RMS": rms, "Peak Amplitude": peak, "Crest Factor": crest,
            "Kurtosis": kurt, "Dominant Frequency": dominant_frequency,
            "Frequencies": frequencies, "FFT": magnitude
        }

    def detect_fault(self, test, baseline):
        # These are transparent, provisional screening heuristics for this project.
        # They are not standards-based limits and must be calibrated/validated
        # against labelled data for a particular machine and operating condition.
        indicators = []
        if test["RMS"] > baseline["RMS"] * 1.25:
            indicators.append("RMS vibration level increased")
        if test["Peak Amplitude"] > baseline["Peak Amplitude"] * 1.30:
            indicators.append("Peak vibration increased")
        if test["Crest Factor"] > baseline["Crest Factor"] + 0.8:
            indicators.append("Crest factor increased")
        if test["Kurtosis"] > baseline["Kurtosis"] + 1.5:
            indicators.append("Kurtosis increased")
        frequency_limit = max(5.0, baseline["Dominant Frequency"] * 0.20)
        if abs(test["Dominant Frequency"] - baseline["Dominant Frequency"]) > frequency_limit:
            indicators.append("Dominant frequency shifted")

        if len(indicators) >= 2:
            return "ABNORMAL VIBRATION DETECTED", indicators
        if len(indicators) == 1:
            return "POSSIBLE ABNORMALITY - REVIEW REQUIRED", indicators
        return "NO SIGNIFICANT ABNORMALITY DETECTED", indicators

    def _show_status(self, status, indicators):
        if status.startswith("ABNORMAL"):
            bg, fg = "#FCE9E6", "#A94335"
            explanation = "Several vibration features differ from the normal baseline. Stop-and-inspect decisions should follow the machine's approved safety procedure."
        elif status.startswith("POSSIBLE"):
            bg, fg = "#FFF4D9", "#8A6418"
            explanation = "One feature crossed its screening threshold. Review the signal and collect/verify measurements before drawing a conclusion."
        else:
            bg, fg = "#E5F3EC", "#26734D"
            explanation = "No selected feature crossed its screening threshold compared with the uploaded baseline."
        self.status_label.config(text=status, bg=bg, fg=fg)
        details = ("Indicators: " + "; ".join(indicators)) if indicators else "Indicators: none crossed the selected thresholds."
        self.explanation_label.config(text=explanation + "  " + details)

    def analyse(self):
        try:
            if self.test_data is None or self.baseline_data is None:
                messagebox.showwarning(
                    "Input required",
                    "Please upload BOTH the machine test file and the normal baseline file (CSV or MAT)."
                )
                return
            fs = float(self.fs_entry.get())
            cutoff = float(self.cutoff_entry.get())
            if not np.isfinite(fs) or fs <= 0:
                raise ValueError("Sampling frequency must be a finite positive number.")
            if not np.isfinite(cutoff) or not 0 < cutoff < fs / 2:
                raise ValueError(
                    "Cutoff frequency must be greater than 0 and less than "
                    "half the sampling frequency (Nyquist frequency)."
                )

            if not self.test_column.get() or not self.base_column.get():
                raise ValueError("Please select a numeric signal column for both files.")

            # Keep missing values visible to process_signal(), which rejects them.
            # Dropping samples here would compress the time axis and distort FFT results.
            test_values = pd.to_numeric(
                self.test_data[self.test_column.get()], errors="coerce"
            ).to_numpy()
            base_values = pd.to_numeric(
                self.baseline_data[self.base_column.get()], errors="coerce"
            ).to_numpy()

            original, filtered = self.process_signal(test_values, fs, cutoff)
            _, base_filtered = self.process_signal(base_values, fs, cutoff)

            test = self.extract_features(filtered, fs)
            baseline = self.extract_features(base_filtered, fs)
            status, indicators = self.detect_fault(test, baseline)
            self._show_status(status, indicators)

            for item in self.metrics.get_children():
                self.metrics.delete(item)
            names = ["RMS", "Peak Amplitude", "Crest Factor", "Kurtosis", "Dominant Frequency"]
            for name in names:
                b, v = baseline[name], test[name]
                unit = " Hz" if name == "Dominant Frequency" else ""
                if abs(b) > 1e-12:
                    change = f"{((v - b) / abs(b)) * 100:+.1f}%"
                else:
                    change = "N/A" if abs(v) < 1e-12 else "Baseline is zero"
                row_tag = "even" if len(self.metrics.get_children()) % 2 == 0 else "odd"
                self.metrics.insert("", "end", values=(
                    name, f"{b:.4f}{unit}", f"{v:.4f}{unit}", change
                ), tags=(row_tag,))

            # Plot both signals in time and frequency domains.
            base_time = np.arange(len(base_filtered)) / fs
            test_time = np.arange(len(filtered)) / fs

            plot_specs = [
                (self.axes[0, 0], base_time, base_filtered,
                 "NORMAL • TIME DOMAIN", "Time (seconds)", "Amplitude", "#167D8D"),
                (self.axes[1, 0], test_time, filtered,
                 "TEST MACHINE • TIME DOMAIN", "Time (seconds)", "Amplitude", "#E4775D"),
            ]
            for ax, x, y, title, xlabel, ylabel, color in plot_specs:
                ax.clear()
                ax.set_facecolor("#F7F9FC")
                ax.plot(x, y, color=color, linewidth=0.9)
                ax.set_title(title, fontsize=10, fontweight="bold", color="#172B4D", pad=8)
                ax.set_xlabel(xlabel, fontsize=9)
                ax.set_ylabel(ylabel, fontsize=9)
                ax.tick_params(labelsize=9, colors="#66758A")
                ax.grid(True, alpha=0.28, color="#B8C6D6", linewidth=0.7)
                for spine in ax.spines.values():
                    spine.set_color("#DCE4EE")
                    spine.set_linewidth(0.8)

            freq_specs = [
                (self.axes[0, 1], baseline, "NORMAL • FREQUENCY DOMAIN", "#6484B8"),
                (self.axes[1, 1], test, "TEST MACHINE • FREQUENCY DOMAIN", "#E4775D"),
            ]
            for ax, features, title, color in freq_specs:
                ax.clear()
                ax.set_facecolor("#F7F9FC")
                frequencies = features["Frequencies"]
                magnitude = features["FFT"]
                # Ignore the DC bin and display the useful spectrum up to Nyquist.
                ax.plot(frequencies[1:], magnitude[1:], color=color, linewidth=1.0)
                ax.set_title(title, fontsize=10, fontweight="bold", color="#172B4D", pad=8)
                ax.set_xlabel("Frequency (Hz)", fontsize=9)
                ax.set_ylabel("Magnitude", fontsize=9)
                ax.tick_params(labelsize=9, colors="#66758A")
                ax.grid(True, alpha=0.28, color="#B8C6D6", linewidth=0.7)
                for spine in ax.spines.values():
                    spine.set_color("#DCE4EE")
                    spine.set_linewidth(0.8)

            self.figure.tight_layout(pad=2.0)
            self.canvas.draw_idle()

        except Exception as exc:
            messagebox.showerror("Analysis error", str(exc))


if __name__ == "__main__":
    root = tk.Tk()
    app = VibrationMonitor(root)
    root.mainloop()
