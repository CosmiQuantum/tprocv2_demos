import numpy as np
import os
import sys
sys.path.append(os.path.abspath("/home/quietuser/Documents/GitHub/tprocv2_demos/qick_tprocv2_experiments_mux/"))
from tprocv2_demos.qick_tprocv2_experiments_mux.socProxy import makeProxy
from section_002_res_spec_ge_mux import ResonanceSpectroscopy
from section_004_qubit_spec_ge import QubitSpectroscopy
from section_006_amp_rabi_ge import AmplitudeRabiExperiment
from section_007_T1_ge import T1Measurement
from section_008_save_data_to_h5 import Data_H5
from match_h5files_to_pngs_get_timestamps import load_h5_png_map, create_h5_png_map
from section_009_T2R_ge import T2RMeasurement
from section_010_T2E_ge import T2EMeasurement
#from expt_config import *
from pathlib import Path
from collections import OrderedDict
import glob
import re
import h5py
import datetime
import ast
import os
import matplotlib.pyplot as plt
import allantools
from iminuit import Minuit
from scipy.stats import norm
from scipy.optimize import curve_fit
import matplotlib.dates as mdates
from matplotlib.ticker import StrMethodFormatter
import numpy as np

class T1VsTime:
    def __init__(self, outerFolder_save_plots, figure_quality, final_figure_quality, number_of_qubits, top_folder_dates, save_figs, fit_saved,
                 signal, run_name, fridge, run_number, exp_name = 'ge', per_pt_errs = False):
        self.outerFolder_save_plots = outerFolder_save_plots
        self.save_figs = save_figs
        self.fit_saved = fit_saved
        self.run_number = run_number
        self.signal = signal
        self.figure_quality = figure_quality
        self.run_name = run_name
        self.number_of_qubits = number_of_qubits
        self.final_figure_quality = final_figure_quality
        self.top_folder_dates = top_folder_dates
        self.fridge = fridge
        self.per_pt_errs = per_pt_errs
        self.exp_name = exp_name

    def datetime_to_unix(self, dt):
        # Convert to Unix timestamp
        unix_timestamp = int(dt.timestamp())
        return unix_timestamp

    def unix_to_datetime(self, unix_timestamp):
        # Convert the Unix timestamp to a datetime object
        dt = datetime.fromtimestamp(unix_timestamp)
        return dt

    def create_folder_if_not_exists(self, folder):
        """Creates a folder at the given path if it doesn't already exist."""
        if not os.path.exists(folder):
            os.makedirs(folder)

    def exponential(self, x, a, b, c, d):
        return a * np.exp(-(x - b) / c) + d

    def optimal_bins(self, data):
        n = len(data)
        if n == 0:
            return {}
        # Sturges' Rule
        sturges_bins = int(np.ceil(np.log2(n) + 1))
        return sturges_bins

    def process_string_of_nested_lists(self, data):
        # Remove extra whitespace and non-numeric characters.
        data = re.sub(r'\s*\[(\s*.*?\s*)\]\s*', r'[\1]', data)
        data = data.replace('[ ', '[')
        data = data.replace('[ ', '[')
        data = data.replace('[ ', '[')

        cleaned_data = ''.join(c for c in data if c.isdigit() or c in ['-', '.', ' ', 'e', '[', ']'])
        pattern = r'\[(.*?)\]'  # Regular expression to match data within brackets
        matches = re.findall(pattern, cleaned_data)
        result = []
        for match in matches:
            numbers = [float(x.strip('[').strip(']').replace("'", "").replace(" ", "").replace("  ", "")) for x in match.split()] # Convert strings to integers
            result.append(numbers)

        return result


    def process_h5_data(self, data):
        # Check if the data is a byte string; decode if necessary.
        if isinstance(data, bytes):
            data_str = data.decode()
        elif isinstance(data, str):
            data_str = data
        else:
            raise ValueError("Unsupported data type. Data should be bytes or string.")

        # Remove extra whitespace and non-numeric characters.
        cleaned_data = ''.join(c for c in data_str if c.isdigit() or c in ['-', '.', ' ', 'e'])

        # Split into individual numbers, removing empty strings.
        numbers = [float(x) for x in cleaned_data.split() if x]
        return numbers

    def string_to_float_list(self, input_string):
        try:
            # Remove 'np.float64()' parts
            cleaned_string = input_string.replace('np.float64(', '').replace(')', '')

            # Use ast.literal_eval for safe evaluation
            float_list = ast.literal_eval(cleaned_string)

            # Check if all elements are floats (or can be converted to floats)
            return [float(x) for x in float_list]
        except (ValueError, SyntaxError, TypeError):
            print("Error: Invalid input string format.  It should be a string representation of a list of numbers.")
            return None

    # --- helpers: robust flatten + per-delay collapse ---
    def flatten_numeric(self, x): # this is for when you save T1 shots
        """Flatten arbitrarily nested array-likes into a 1D float array."""
        arr = np.asarray(x, dtype=object).ravel()
        if arr.dtype == object:
            parts = []
            for v in arr:
                parts.append(np.asarray(v).ravel())
            arr = np.concatenate(parts) if len(parts) else np.array([], dtype=float)
        return np.asarray(arr, dtype=float).ravel()

    def collapse_per_delay(self, y, N, reducer="mean"): # this is for when you save T1 shots
        """
        Accepts 1D length N (already per-delay), 1D length N*R (flattened shots),
        or 2D shaped (N, R) or (R, N). Returns 1D length N.
        """
        y = np.asarray(y)
        # allow 2D directly
        if y.ndim == 2:
            if y.shape[0] == N:
                Y = y
            elif y.shape[1] == N:
                Y = y.T
            else:
                raise ValueError(f"Unexpected 2D shape {y.shape} for N={N}")
            return np.median(Y, axis=1) if reducer == "median" else np.mean(Y, axis=1)

        # otherwise coerce to flat and handle N or N*R
        y = self.flatten_numeric(y)
        total = y.size
        if total == N:
            return y
        if total % N != 0:
            raise ValueError(f"signal.size={total} not divisible by N_delays={N}")
        R = total // N
        Y = y.reshape(N, R)
        return np.median(Y, axis=1) if reducer == "median" else np.mean(Y, axis=1)

    def fit_flat_model(self, t, signal, sigma=None):
        """
        Fits the flat model y(t) = d to the data.

        Automatically handles weighted (chi^2) or unweighted (RSS) cases.

        Parameters
        ----------
        t : array-like
            Time values (not used directly but kept for symmetry with other fits)
        signal : array-like
            Measured signal values
        sigma : array-like or None
            Uncertainties. If provided, a weighted chi^2 fit is used.

        Returns
        -------
        flat_obj_val : float
            Minimization objective value (chi^2 if weighted, RSS if unweighted)

        d_fit : float
            Best-fit constant value
        """

        t = np.asarray(t, float)
        signal = np.asarray(signal, float)

        if sigma is not None:
            sigma = np.asarray(sigma, float)

            def flat_obj(d):
                model = np.full_like(signal, d)
                r = (signal - model) / sigma
                return np.sum(r * r)

        else:

            def flat_obj(d):
                model = np.full_like(signal, d)
                r = signal - model
                return np.sum(r * r)

        m = Minuit(flat_obj, d=np.median(signal))
        m.errordef = Minuit.LEAST_SQUARES
        m.migrad()

        flat_obj_val = float(m.fval)
        d_fit = float(m.values["d"])

        return flat_obj_val, d_fit

    def _safe_eval_cfg(self, cfg_str): # copy of the one inside the offline replica class at the bottom
        s = re.sub(r"<qick\.asm_v2\.QickParam object at 0x[0-9a-fA-F]+>", "None", cfg_str)
        s = re.sub(r"np\.float64\(\s*([^)]+)\s*\)", r"float(\1)", s)
        safe_globals = {"np": np, "array": np.array, "float": float, "__builtins__": {}}
        return eval(s, safe_globals)

    def get_res_length_from_old_configs(self, configs_dir):
        """
        For QUIET runs 4 and 5, read res_length from the old config H5 files stored in:

            .../study_data/Data_h5/configs/

        Expected files may include:
            expt_cfg.h5
            sys_config.h5

        Returns
        -------
        res_length : float
            The readout length if found. Returns np.nan if not found.
        """
        if not os.path.isdir(configs_dir):
            print(f"[WARN] Configs directory does not exist: {configs_dir}")
            return np.nan

        # Look through all .h5 config files in the configs folder
        config_files = glob.glob(os.path.join(configs_dir, "*.h5"))

        if len(config_files) == 0:
            print(f"[WARN] No .h5 config files found in: {configs_dir}")
            return np.nan

        for cfg_file in config_files:
            try:
                with h5py.File(cfg_file, "r") as f:
                    if "res_length" not in f:
                        continue

                    raw = f["res_length"][()]

                    # In your test, this was bytes like b"4.75"
                    if isinstance(raw, bytes):
                        res_length = float(raw.decode())
                    else:
                        res_length = float(raw)

                    return res_length

            except Exception as err:
                print(f"[WARN] Could not read res_length from {cfg_file}: {err}")

        print(f"[WARN] Could not find res_length in any config file in: {configs_dir}")
        return np.nan

    def run(self, return_errs = False, exp_extension='', process_shots = False, use_png_timestamps = False, return_rnds = False,
                    use_offline_if_no_qick_avg = False):
        import datetime

        if use_png_timestamps:
            # This is a setting used to extract the timestamps in the png file names instead of using the ones
            # stored inside the h5 files (which mark the time that the file was saved, not when the meas was done).
            # --- loader for the h5–png map -----------------
            map_loader = load_h5_png_map()

        # ----------Load/get data------------------------
        t1_vals = {i: [] for i in range(self.number_of_qubits)}
        t1_errs = {i: [] for i in range(self.number_of_qubits)}
        I_per_pt_errs = {i: [] for i in range(self.number_of_qubits)} # to store the errors of each point in the I-T1 curve
        Q_per_pt_errs = {i: [] for i in range(self.number_of_qubits)} # to store the errors of each point in the Q-T1 curve
        rounds = {i: [] for i in range(self.number_of_qubits)} #RR data-taking round numbers
        date_times = {i: [] for i in range(self.number_of_qubits)} # to store timestamps of when h5 files were saved
        res_lengths = {i: [] for i in range(self.number_of_qubits)} # to store readout/pulse lengths

        timestamp_dir = "" ""
        for folder_date in self.top_folder_dates:
            if self.fridge.upper() == 'QUIET':
                timestamp_dir = f"/exp/cosmiq/data/QUIET/QICK_data/{self.run_name}/{folder_date}"
                    # f"/exp/cosmiq/data/QUIET/QICK_data/{self.run_name}/{folder_date}" # CEPH
                    # fr"C:\Users\Arianna\Documents\Grad\Research\CosmicQ\QUIET\{self.run_name}\{folder_date}" # Arianna's pc
                    # f"/data/QICK_data/{self.run_name}/{folder_date}" # qubituser-daq01
                outerFolder = timestamp_dir + "/study_data/"
                #print('Looking inside: ', timestamp_dir)
            elif self.fridge.upper() == 'NEXUS':
                outerFolder = f"/home/nexusadmin/qick/NEXUS_sandbox/Data/{self.run_name}/" + folder_date + "/"
            else:
                raise ValueError("fridge must be either 'QUIET' or 'NEXUS'")

            if use_png_timestamps:
                # --- Recreate and load the H5-PNG mapping for this date folder ---
                map_path = os.path.join(timestamp_dir, "documentation/h5_png_timestamp_map.h5")

                try:
                    mapping_data = map_loader.load_map(map_path)
                    print(f"[INFO] Successfully regenerated and loaded mapping at {map_path}.")
                except FileNotFoundError:
                    raise  # Preserve the error when required PNG files are missing
                except Exception as e:
                    print(f"[WARN] Failed to regenerate mapping: {e}")
                    mapping_data = None

            # ------------------------------------------------Load/Plot/Save T1----------------------------------------------
            if '_' in exp_extension:
                outerFolder_expt = outerFolder + f"/Data_h5/t1{exp_extension}/"
            else:
                outerFolder_expt = outerFolder + "/Data_h5/t1_ge/"
            h5_files = glob.glob(os.path.join(outerFolder_expt, "*.h5"))
            # #print(outerFolder_expt)
            # soc, soccfg = makeProxy()

            for h5_file in h5_files:
                save_round = h5_file.split('Num_per_batch')[-1].split('.')[0]
                H5_class_instance = Data_H5(h5_file)
                load_data = H5_class_instance.load_from_h5(data_type=f't1{exp_extension}', save_r=int(save_round))
                # if '01-27' in outerFolder_expt:
                #     print(load_data)
                # Define specific days to exclude
                exclude_dates = {
                    datetime.date(2025, 1, 26),  # power outage
                    datetime.date(2025, 1, 29),  # HEMT Issues
                    datetime.date(2025, 1, 30),  # HEMT Issues
                    datetime.date(2025, 1, 31)  # Optimization Issues and non RR work in progress
                }

                for q_key in load_data[f't1{exp_extension}']:
                    # Run 9 patch, accidentally took punched out data for Q4, bad.
                    if ("AB_paper_data_batch1_25dB_DACatten_noQ5/2026-04-17_00-34-47" in folder_date
                        and int(q_key) == 3):
                        print(f"Skipping Q4 data due to punchout in {self.run_name}/{folder_date}")
                        continue
                    # Run 9c patch: Skip Q5 for run 9c, data is not usable or trustworthy due to strong TLS effects
                    if (int(q_key) == 4 and "run9c" in str(self.run_name).replace("\\", "/")):
                        print(f"Skipping Q5 for run 9c in {self.run_name}. It is not usable/trustworthy due to TLS effects.",flush=True)
                        continue
                    for dataset in range(len(load_data[f't1{exp_extension}'][q_key].get('Dates', [])[0])):
                        if 'nan' in str(load_data[f't1{exp_extension}'][q_key].get('Dates', [])[0][dataset]):
                            continue
                        # T1 = load_data['T1'][q_key].get('T1', [])[0][dataset]
                        # errors = load_data['T1'][q_key].get('Errors', [])[0][dataset]
                        date = datetime.datetime.fromtimestamp(load_data[f't1{exp_extension}'][q_key].get('Dates', [])[0][dataset])

                        # cutoff when we switched to saving both averaged arrays *and* shots under Ishots/Qshots, QUIET run 8
                        cutoff_dt = datetime.datetime(2025, 10, 24, 13, 58, 37)

                        # Skip processing if the date (as a date object) is in the excluded set
                        if date.date() in exclude_dates:
                            print(f"Skipping data for {date} (excluded date)")
                            continue

                        # Reset to the original processing preference for each dataset
                        process_shots_current = process_shots

                        # Handle Run 8 exceptions
                        if self.run_number == 8 and self.fridge.upper() == "QUIET":
                            if os.path.basename(folder_date.rstrip("/")) == "2025-10-24_01-41-30":
                                process_shots_current = False  # QICK averages only
                            elif date < cutoff_dt:
                                process_shots_current = process_shots or use_offline_if_no_qick_avg
                                if not process_shots_current:
                                    continue  # Skip shots-only data

                        # H5 keys containing raw IQ shots
                        I_key, Q_key = ('I', 'Q') if date < cutoff_dt else ('Ishots', 'Qshots')

                        if (self.run_number == 4 or self.run_number == 5
                            or (self.run_number == 6 and ("2025-02-21" in folder_date or "2025-02-22" in folder_date))):
                            configs_dir = os.path.join(outerFolder, "Data_h5", "configs")
                            res_length = self.get_res_length_from_old_configs(configs_dir)
                        else:
                            q_data = load_data[f't1{exp_extension}'][q_key]
                            exp_config_str = q_data['Exp Config'][0][dataset].decode()
                            syst_config_str = q_data["Syst Config"][0][dataset].decode()
                            exp_cfg = self._safe_eval_cfg(exp_config_str)
                            syst_cfg = self._safe_eval_cfg(syst_config_str)
                            res_length = float(syst_cfg.get("res_length", np.nan))

                        # --- make per-shot data compatible with per-delay fitting --------------------------------
                        if process_shots_current:
                            # --- process IQ shots and turn them into IQ arrays (using Arianna's func, not QICK) --------------------------------
                            print("Processing shots...")

                            # --- raw shots from H5 ---
                            Ishots_raw = self.process_h5_data(load_data[f't1{exp_extension}'][q_key][I_key][0][dataset].decode())
                            Qshots_raw = self.process_h5_data(load_data[f't1{exp_extension}'][q_key][Q_key][0][dataset].decode())

                            # --- path to the soccfg dump (txt file made with save_run_soccfg_params.py) ---
                            if self.run_number == 10: # This should work
                                soccfg_dump_path = "/exp/cosmiq/data/QUIET/QICK_data/run10/6transmon/run10_soccfg_params/soccfg_full_dump_2026-10-27_11-18-01_firmware_during_run10.txt"
                            if self.run_number == 9: #This works
                                soccfg_dump_path = "/exp/cosmiq/data/QUIET/QICK_data/run9/6transmon/run9_soccfg_params/soccfg_full_dump_2026-04-20_21-30-15_firmware_during_run9.txt"
                                    #"/data/QICK_data/run9/6transmon/run9_soccfg_params/soccfg_full_dump_2026-04-20_21-30-15_firmware_during_run9.txt" #daq01
                            if self.run_number == 8:  # This works
                                soccfg_dump_path = "/exp/cosmiq/data/QUIET/QICK_data/run8/6transmon/run8_soccfg_params/soccfg_full_dump_2025-11-10_15-14-35_firmware_during_run8_updated.txt"
                                    # r"C:\Users\Arianna\Documents\Grad\Research\CosmicQ\QUIET\run8\soccfg_full_dump_2025-11-10_15-14-35_firmware_during_run8_updated.txt"
                                    # "/data/QICK_data/run8/6transmon/run8_soccfg_params/soccfg_full_dump_2025-11-10_15-14-35_firmware_during_run8_updated.txt"
                            elif self.run_number == 6:  # This doesn't work yet (shots need to be processed diff for run 6) but the skeleton is set up
                                soccfg_dump_path = "/data/QICK_data/run6/6transmon/loud2_soccfg_params/soccfg_full_dump_2025-11-04_16-30-54_firmware_during_run6.txt"

                            # --- init offline replica (no live soccfg) and set it up from strings + dump ---
                            replica = OfflineAcquireReplica(remove_offset=True, length_norm=True, edge_counting=False)
                            replica.setup_offline_from_strings(
                                exp_config_str,
                                syst_config_str,
                                soccfg_dump_path,
                                qubit_index=int(q_key))

                            exp_cfg = replica._safe_eval_cfg(exp_config_str)
                            syst_cfg = replica._safe_eval_cfg(syst_config_str)

                            # Pull steps/reps from Syst Config first; fall back to Exp Config only if missing. Sys config is the updated one in each measurement during RR
                            steps = int(syst_cfg.get('steps'))
                            reps = int(syst_cfg.get('reps'))
                            # rounds not needed here; H5 holds one round

                            # --- coerce raw shots to (rounds, N, reps) before averaging ---
                            Ishots = replica.coerce_to_rounds_N_reps(Ishots_raw, steps, reps)
                            Qshots = replica.coerce_to_rounds_N_reps(Qshots_raw, steps, reps)

                            # --- acquire (software average over a single round) ---
                            I, Q, I_errs, Q_errs = replica.acquire_offline(Ishots, Qshots, soft_avgs=1, per_pt_errs = self.per_pt_errs)
                        # -----------------------------------------------------------------------------------------------
                        else:
                            I = self.process_h5_data(load_data[f't1{exp_extension}'][q_key].get('I', [])[0][dataset].decode())
                            Q = self.process_h5_data(load_data[f't1{exp_extension}'][q_key].get('Q', [])[0][dataset].decode())
                            I_errs = None
                            Q_errs = None

                        delay_times = self.process_h5_data(load_data[f't1{exp_extension}'][q_key].get('Delay Times', [])[0][dataset].decode())
                        round_num = load_data[f't1{exp_extension}'][q_key].get('Round Num', [])[0][dataset]

                        if len(I) > 0:
                            T1_class_instance = T1Measurement(q_key, self.number_of_qubits, self.outerFolder_save_plots, round_num, self.signal, self.save_figs,
                                                              fit_data=True)
                            q1_fit_exponential, T1_err, T1_est, fit_info = T1_class_instance.t1_fit_iminuit(I, Q, delay_times)
                            if T1_est < 0:
                                print("The value is negative, continuing...")
                                continue

                            if T1_est > 600:
                                print("The value is above 600 us, this is a bad fit, continuing...")
                                continue

                            # ------------------------ Quality cut: flat BIC vs exponential BIC test---------------------
                            t = fit_info["t"]
                            signal = fit_info["signal"]
                            sigma = fit_info["sigma"]

                            flat_obj_val, d_flat = self.fit_flat_model(t, signal, sigma)

                            k_flat = 1
                            n = len(t)

                            # determine correct BIC formula
                            if sigma is not None:
                                # weighted case (objective = chi^2)
                                bic_flat = flat_obj_val + k_flat * np.log(n)
                            else:
                                # unweighted case (objective = RSS)
                                # Smaller RSS = better fit = smaller BIC for that model
                                bic_flat = n * np.log(flat_obj_val / n) + k_flat * np.log(n)

                            bic_exp = fit_info["bic_score"]

                            # if BIC score is larger than zero -> exponential is better! (good T1 curve)
                            # if BIC score is less than zero -> data looks flat
                            delta_bic = bic_flat - bic_exp

                            if delta_bic < 35:
                                # I verified this BIC score for runs 4-10 and it worked well for ALL of them! No bad fits left.
                                continue
                            #---------------------------------------------------------------------------------------------

                            ## To look at T1 plots of data that made it through you can uncomment this:
                            ## and remember to set save figs to true in analysis master script
                            #T1_class_instance.plot_results(I, Q, delay_times, folder_date, iminuit_fit_instead=True)

                            # if T1_err >= 0.8 * T1_est:
                            #     print(
                            #         f"Skipping T1 = {T1_est:.3f} µs because its error {T1_err:.3f} µs is >= 80% of its value.")
                            #     continue

                            # --- use PNG filename timestamp from mapping if available ---
                            # The PNG timestamp is more accurate than the H5 timestamp, which records when the file was saved.
                            if use_png_timestamps:
                                if mapping_data is None:
                                    continue  # skip if no mapping file for this timestamp_dir

                                # Mapping uses experiment='t1_ge', qubit as 1-indexed
                                qubit_in_map = int(q_key) + 1
                                subset = map_loader.filter_by(mapping_data, experiment=f"t1{exp_extension}",
                                                              qubit=qubit_in_map, round=round_num)

                                if len(subset) == 0:
                                    continue  # skip if no mapping match for this qubit/round

                                try:
                                    png_ts = subset[0]["png_timestamp"]
                                    if isinstance(png_ts, bytes):
                                        png_ts = png_ts.decode()
                                    png_dt = datetime.datetime.strptime(png_ts, "%Y-%m-%d_%H-%M-%S")
                                    date_str = png_dt.strftime("%Y-%m-%d %H:%M:%S")  # from PNG file
                                except (ValueError, TypeError, AttributeError):
                                    continue  # skip if PNG timestamp has an invalid format
                            else:
                                date_str = date.strftime("%Y-%m-%d %H:%M:%S")  # og way, from H5 file

                            # --- store accepted T1 results only after timestamp validation to keep arrays aligned ---
                            t1_vals[q_key].append(T1_est)
                            t1_errs[q_key].append(T1_err)
                            rounds[q_key].append(round_num)
                            res_lengths[q_key].append(res_length)
                            date_times[q_key].append(date_str)

                            # --- store per-point errors too, only if we had process_shots ---
                            if process_shots:
                                I_per_pt_errs[int(q_key)].append(I_errs)
                                Q_per_pt_errs[int(q_key)].append(Q_errs)

                            del T1_class_instance

                del H5_class_instance

        if return_errs:
            if process_shots:
                if return_rnds:
                    return date_times, t1_vals, t1_errs, I_per_pt_errs, Q_per_pt_errs, res_lengths, rounds
                else:
                    return date_times, t1_vals, t1_errs, I_per_pt_errs, Q_per_pt_errs, res_lengths
            else:
                if return_rnds:
                    return date_times, t1_vals, t1_errs, res_lengths, rounds
                else:
                    return date_times, t1_vals, t1_errs, res_lengths
        else:
            if return_rnds:
                return date_times, t1_vals, res_lengths, rounds
            else:
                return date_times, t1_vals, res_lengths

    def run_act_reset(self, return_errs=False, process_shots=False, use_png_timestamps=False, exp_extension = "_ge"):
        import datetime

        data_type = f"t1_{exp_extension}_active_reset_12corr"

        if use_png_timestamps:
            map_loader = load_h5_png_map()

        t1_vals = {i: [] for i in range(self.number_of_qubits)}
        t1_errs = {i: [] for i in range(self.number_of_qubits)}
        I_per_pt_errs = {i: [] for i in range(self.number_of_qubits)}
        Q_per_pt_errs = {i: [] for i in range(self.number_of_qubits)}
        rounds = []
        reps = []
        file_names = []
        date_times = {i: [] for i in range(self.number_of_qubits)}
        res_lengths = {i: [] for i in range(self.number_of_qubits)}
        mean_values = {}
        timestamp_dir = ""

        for folder_date in self.top_folder_dates:
            if self.fridge.upper() == "QUIET":
                timestamp_dir = f"/data/QICK_data/{self.run_name}/{folder_date}"
                # timestamp_dir = f"/exp/cosmiq/data/QUIET/QICK_data/{self.run_name}/{folder_date}"  # CEPH
                # timestamp_dir = fr"C:\Users\Arianna\Documents\Grad\Research\CosmicQ\QUIET\{self.run_name}\{folder_date}"
                outerFolder = timestamp_dir + "/study_data/"
            elif self.fridge.upper() == "NEXUS":
                outerFolder = f"/home/nexusadmin/qick/NEXUS_sandbox/Data/{self.run_name}/{folder_date}/"
            else:
                raise ValueError("fridge must be either 'QUIET' or 'NEXUS'")

            if use_png_timestamps:
                # --- Recreate and load the H5-PNG mapping for this date folder ---
                map_path = os.path.join(timestamp_dir, "documentation/h5_png_timestamp_map.h5")

                try:
                    mapping_data = map_loader.load_map(map_path)
                    print(f"[INFO] Successfully regenerated and loaded mapping at {map_path}.")
                except FileNotFoundError:
                    raise  # Preserve the error when required PNG files are missing
                except Exception as e:
                    print(f"[WARN] Failed to regenerate mapping: {e}")
                    mapping_data = None

            outerFolder_expt = outerFolder + "/Data_h5/t1_ge_active_reset_12corr/"
            h5_files = glob.glob(os.path.join(outerFolder_expt, "*.h5"))

            for h5_file in h5_files:
                save_round = h5_file.split("Num_per_batch")[-1].split(".")[0]
                H5_class_instance = Data_H5(h5_file)
                load_data = H5_class_instance.load_from_h5(data_type=data_type, save_r=int(save_round))

                exclude_dates = {
                    datetime.date(2025, 1, 26),
                    datetime.date(2025, 1, 29),
                    datetime.date(2025, 1, 30),
                    datetime.date(2025, 1, 31)
                }

                for q_key in load_data[data_type]:
                    q_idx = int(q_key)

                    if "AB_paper_data_batch1_25dB_DACatten_noQ5/2026-04-17_00-34-47" in folder_date and q_idx == 3:
                        print(f"Skipping Q4 data due to punchout in {self.run_name}/{folder_date}")
                        continue

                    if q_idx == 4 and "run9c" in str(self.run_name).replace("\\", "/"):
                        print(
                            f"Skipping Q5 for run 9c in {self.run_name}. It is not usable/trustworthy due to TLS effects.",
                            flush=True)
                        continue

                    q_data = load_data[data_type][q_key]

                    for dataset in range(len(q_data.get("Dates", [])[0])):
                        date_raw = q_data.get("Dates", [])[0][dataset]
                        if "nan" in str(date_raw):
                            continue

                        date = datetime.datetime.fromtimestamp(date_raw)
                        cutoff_dt = datetime.datetime(2025, 10, 24, 13, 58, 37)

                        if date.date() in exclude_dates:
                            print(f"Skipping data for {date} (excluded date)")
                            continue

                        if folder_date == "2025-10-24_01-41-30":
                            process_shots = False

                        if date < cutoff_dt:
                            I_key, Q_key = "I", "Q"
                        else:
                            I_key, Q_key = "Ishots", "Qshots"

                        if self.run_number in [4, 5] or (
                                self.run_number == 6 and ("2025-02-21" in folder_date or "2025-02-22" in folder_date)):
                            configs_dir = os.path.join(outerFolder, "Data_h5", "configs")
                            res_length = self.get_res_length_from_old_configs(configs_dir)
                        else:
                            exp_config_str = q_data["Exp Config"][0][dataset].decode()
                            syst_config_str = q_data["Syst Config"][0][dataset].decode()
                            exp_cfg = self._safe_eval_cfg(exp_config_str)
                            syst_cfg = self._safe_eval_cfg(syst_config_str)
                            res_length = float(syst_cfg.get("res_length", np.nan))

                        if process_shots:
                            print("Processing active-reset T1 shots...")
                            Ishots_raw = self.process_h5_data(q_data[I_key][0][dataset].decode())
                            Qshots_raw = self.process_h5_data(q_data[Q_key][0][dataset].decode())

                            if self.run_number == 9:
                                soccfg_dump_path = "/exp/cosmiq/data/QUIET/QICK_data/run9/6transmon/run9_soccfg_params/soccfg_full_dump_2026-04-20_21-30-15_firmware_during_run9.txt"
                            elif self.run_number == 8:
                                soccfg_dump_path = "/exp/cosmiq/data/QUIET/QICK_data/run8/6transmon/run8_soccfg_params/soccfg_full_dump_2025-11-10_15-14-35_firmware_during_run8_updated.txt"
                            elif self.run_number == 6:
                                soccfg_dump_path = "/data/QICK_data/run6/6transmon/loud2_soccfg_params/soccfg_full_dump_2025-11-04_16-30-54_firmware_during_run6.txt"
                            else:
                                raise ValueError(f"Shot processing is not configured for run {self.run_number}.")

                            replica = OfflineAcquireReplica(remove_offset=True, length_norm=True, edge_counting=False)
                            replica.setup_offline_from_strings(exp_config_str, syst_config_str, soccfg_dump_path,
                                                               qubit_index=q_idx)

                            exp_cfg = replica._safe_eval_cfg(exp_config_str)
                            syst_cfg = replica._safe_eval_cfg(syst_config_str)
                            steps = int(syst_cfg.get("steps"))
                            reps = int(syst_cfg.get("reps"))

                            Ishots = replica.coerce_to_rounds_N_reps(Ishots_raw, steps, reps)
                            Qshots = replica.coerce_to_rounds_N_reps(Qshots_raw, steps, reps)
                            I, Q, I_errs, Q_errs = replica.acquire_offline(Ishots, Qshots, soft_avgs=1,
                                                                           per_pt_errs=self.per_pt_errs)
                        else:
                            I = self.process_h5_data(q_data.get("I", [])[0][dataset].decode())
                            Q = self.process_h5_data(q_data.get("Q", [])[0][dataset].decode())
                            I_errs = None
                            Q_errs = None

                        delay_times = self.process_h5_data(q_data.get("Delay Times", [])[0][dataset].decode())
                        round_num = q_data.get("Round Num", [])[0][dataset]

                        if len(I) > 0:
                            T1_class_instance = T1Measurement(q_idx, self.number_of_qubits, self.outerFolder_save_plots,
                                                              round_num, self.signal, self.save_figs, fit_data=True)

                            try:
                                q1_fit_exponential, T1_err, T1_est, fit_info = T1_class_instance.t1_fit_iminuit(I, Q,
                                                                                                                delay_times)
                            except Exception as e:
                                print(f"Active-reset T1 fit failed due to error: {e}")
                                del T1_class_instance
                                continue

                            if T1_est < 0:
                                print("The value is negative, continuing...")
                                del T1_class_instance
                                continue

                            if T1_est > 600:
                                print("The value is above 600 us, this is a bad fit, continuing...")
                                del T1_class_instance
                                continue

                            t = fit_info["t"]
                            signal = fit_info["signal"]
                            sigma = fit_info["sigma"]
                            flat_obj_val, d_flat = self.fit_flat_model(t, signal, sigma)
                            k_flat = 1
                            n = len(t)

                            if sigma is not None:
                                bic_flat = flat_obj_val + k_flat * np.log(n)
                            else:
                                bic_flat = n * np.log(flat_obj_val / n) + k_flat * np.log(n)

                            bic_exp = fit_info["bic_score"]
                            delta_bic = bic_flat - bic_exp

                            if delta_bic < 35:
                                continue

                            # T1_class_instance.plot_results(I, Q, delay_times, folder_date, iminuit_fit_instead=True)

                            # if T1_err >= 0.8 * T1_est:
                            #     print(f"Skipping T1 = {T1_est:.3f} us because its error {T1_err:.3f} us is >= 80% of its value.")
                            #     continue

                            # --- use PNG filename timestamp from mapping if available ---
                            # The PNG timestamp is more accurate than the H5 timestamp, which records when the file was saved.
                            if use_png_timestamps:
                                if mapping_data is None:
                                    continue  # skip if no mapping file for this timestamp_dir

                                # Mapping uses experiment='t1_ge', qubit as 1-indexed
                                qubit_in_map = int(q_key) + 1
                                subset = map_loader.filter_by(mapping_data, experiment=f"t1{exp_extension}",
                                                              qubit=qubit_in_map, round=round_num)

                                if len(subset) == 0:
                                    continue  # skip if no mapping match for this qubit/round

                                try:
                                    png_ts = subset[0]["png_timestamp"]
                                    if isinstance(png_ts, bytes):
                                        png_ts = png_ts.decode()
                                    png_dt = datetime.datetime.strptime(png_ts, "%Y-%m-%d_%H-%M-%S")
                                    date_str = png_dt.strftime("%Y-%m-%d %H:%M:%S")  # from PNG file
                                except (ValueError, TypeError, AttributeError):
                                    continue  # skip if PNG timestamp has an invalid format
                            else:
                                date_str = date.strftime("%Y-%m-%d %H:%M:%S")  # og way, from H5 file

                            # --- store accepted T1 results only after timestamp validation to keep arrays aligned ---
                            t1_vals[q_key].append(T1_est)
                            t1_errs[q_key].append(T1_err)
                            rounds[q_key].append(round_num)
                            res_lengths[q_key].append(res_length)
                            date_times[q_key].append(date_str)

                            # --- store per-point errors too, only if we had process_shots ---
                            if process_shots:
                                I_per_pt_errs[int(q_key)].append(I_errs)
                                Q_per_pt_errs[int(q_key)].append(Q_errs)

                            del T1_class_instance
                            del T1_class_instance

                del H5_class_instance

        if return_errs:
            if process_shots:
                return date_times, t1_vals, t1_errs, I_per_pt_errs, Q_per_pt_errs, res_lengths
            return date_times, t1_vals, t1_errs, res_lengths

        return date_times, t1_vals, res_lengths

    def plot_without_errs(self, date_times, t1_vals, show_legends):
        #---------------------------------plot-----------------------------------------------------
        analysis_folder = f"{self.outerFolder_save_plots}/features_vs_time/"
        self.create_folder_if_not_exists(analysis_folder)

        #----------------To Plot a specific timeframe------------------
        from datetime import datetime
        year = 2025
        month = 1
        day1 = 22  # Start date
        day2 = 23  # End date
        hour_start = 0  # Start hour
        hour_end = 23  # End hour
        start_time = datetime(year, month, day1, hour_start, 0)
        end_time = datetime(year, month, day2, hour_end, 59)
        #-----------------------------------------------------------------

        font = 14
        titles = [f"Qubit {i+1}" for i in range(self.number_of_qubits)]
        colors = ['orange','blue','purple','green','brown','pink']
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        plt.title('T1 Values vs Time',fontsize = font)
        axes = axes.flatten()

        from datetime import datetime
        for i, ax in enumerate(axes):

            if i >= self.number_of_qubits: # If we have fewer qubits than subplots, stop plotting and hide the rest
                ax.set_visible(False)
                continue

            ax.set_title(titles[i], fontsize = font)

            x = date_times[i]
            y = t1_vals[i]

            # Convert strings to datetime objects.
            datetime_objects = [datetime.strptime(date_string, "%Y-%m-%d %H:%M:%S") for date_string in x]

            # Combine datetime objects and y values into a list of tuples and sort by datetime.
            combined = list(zip(datetime_objects, y))
            combined.sort(reverse=True, key=lambda x: x[0])

            if len(combined) == 0:
                # If this qubit has no data, just skip
                ax.set_visible(False)
                continue

            # Unpack them back into separate lists, in order from latest to most recent.
            sorted_x, sorted_y = zip(*combined)
            ax.scatter(sorted_x, sorted_y, color=colors[i])

            # Set x-axis limits for the specific timeframe
            ax.set_xlim(start_time, end_time)

            sorted_x = np.asarray(sorted(x))
            num_points = 5
            indices = np.linspace(0, len(sorted_x) - 1, num_points, dtype=int)

            ax.xaxis.set_major_locator(mdates.AutoDateLocator())  # Automatically choose good tick locations
            # ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))  # Format as month-day
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))  # Show day and time
            ax.tick_params(axis='x', rotation=45)  # Rotate ticks for better readability

            # Disable scientific notation and format y-ticks
            ax.ticklabel_format(style="plain", axis="y")
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))  #decimal places


            if show_legends:
                ax.legend(edgecolor='black')
            ax.set_xlabel('Time', fontsize=font-2)
            ax.set_ylabel('T1 (us)', fontsize=font-2)
            ax.tick_params(axis='both', which='major', labelsize=8)

        plt.tight_layout()
        plt.savefig(analysis_folder + 'T1_vals.pdf', transparent=True, dpi=self.final_figure_quality)
        print('Plot saved to: ', analysis_folder)
        plt.close()

    def plot_with_errs(self, date_times, t1_vals, t1_fit_err, show_legends,exp_extension=''):
        # ---------------------------------plot-----------------------------------------------------
        analysis_folder = f"{self.outerFolder_save_plots}/features_vs_time/"
        self.create_folder_if_not_exists(analysis_folder)

        # ----------------To Plot a specific timeframe------------------
        from datetime import datetime
        # year = 2025
        # month = 1
        # day1 = 22  # Start date
        # day2 = 23  # End date
        # hour_start = 0  # Start hour
        # hour_end = 23  # End hour
        # start_time = datetime(year, month, day1, hour_start, 0)
        # end_time = datetime(year, month, day2, hour_end, 59)
        # -----------------------------------------------------------------

        font = 14
        titles = [f"Qubit {i + 1}" for i in range(self.number_of_qubits)]
        colors = ['orange', 'blue', 'purple', 'green', 'brown', 'palevioletred']
        fig, axes = plt.subplots(2, 3, figsize=(12, 8), sharey=True, sharex=True)
        ext = exp_extension.replace('_', '')
        plt.suptitle(f'T1 Values vs Time {ext}', fontsize=font)
        axes = axes.flatten()

        for i, ax in enumerate(axes):
            if i >= self.number_of_qubits:
                ax.set_visible(False)
                continue

            ax.set_title(titles[i], fontsize=font)

            x = date_times[i]
            y = t1_vals[i]
            err = t1_fit_err[i]

            datetime_objects = [datetime.strptime(date_string, "%Y-%m-%d %H:%M:%S") for date_string in x]

            combined = list(zip(datetime_objects, y, err))
            combined.sort(key=lambda tup: tup[0])
            if len(combined) == 0:
                ax.set_visible(False)
                continue
            sorted_x, sorted_y, sorted_err = zip(*combined)
            sorted_x = np.array(sorted_x)

            #ax.set_xlim(start_time, end_time)
            # ax.set_ylim(25, 150)

            ax.errorbar(
                sorted_x, sorted_y, yerr=sorted_err,
                fmt='o',
                markersize=3,
                color=colors[i],
                ecolor=colors[i],
                elinewidth=1,
                capsize=0,
                alpha=0.5
            )

            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H"))
            ax.tick_params(axis='x', rotation=45)
            plt.setp(ax.get_xticklabels(), ha='right', rotation_mode='anchor')

            ax.ticklabel_format(style="plain", axis="y")

            if show_legends:
                ax.legend(edgecolor='black')
            ax.set_xlabel('Time', fontsize=font - 2)
            ax.set_ylabel('T1 (us)', fontsize=font - 2)
            ax.tick_params(axis='both', which='major', labelsize=14)

        plt.tight_layout()
        plt.savefig(analysis_folder + f'T1_vals{exp_extension}.pdf', transparent=True, dpi=self.final_figure_quality)
        print('Plot saved to:', analysis_folder)
        plt.close()

    def plot_with_errs_single_plot(self, date_times, t1_vals, t1_fit_err, show_legends = True,event_timestamps=None,
                                   event_labels=None, event_colors=None, event_linestyles=None):
        analysis_folder = f"{self.outerFolder_save_plots}/features_vs_time/"
        self.create_folder_if_not_exists(analysis_folder)

        from datetime import datetime
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates

        # year = 2025
        # month = 1
        # day1 = 22
        # day2 = 23
        # hour_start = 0
        # hour_end = 23
        # start_time = datetime(year, month, day1, hour_start, 0)
        # end_time = datetime(year, month, day2, hour_end, 59)
        font = 14
        titles = [f"Qubit {i + 1}" for i in range(self.number_of_qubits)]
        colors = ['orange', 'blue', 'purple', 'green', 'brown', 'pink']

        fig, ax = plt.subplots(figsize=(12, 8))
        fig.suptitle('T1 Values vs Time', fontsize=font)

        for i in range(self.number_of_qubits):
            x = date_times[i]
            y = t1_vals[i]
            err = t1_fit_err[i]
            datetime_objects = [datetime.strptime(date_string, "%Y-%m-%d %H:%M:%S") for date_string in x]
            combined = list(zip(datetime_objects, y, err))
            combined.sort(key=lambda tup: tup[0])
            if len(combined) == 0:
                continue
            sorted_x, sorted_y, sorted_err = zip(*combined)
            sorted_x = np.array(sorted_x)
            ax.errorbar(sorted_x, sorted_y, yerr=sorted_err, fmt='none', ecolor=colors[i], elinewidth=1, capsize=0,
                        label=titles[i] if show_legends else None)
            ax.scatter(sorted_x, sorted_y, s=10, color=colors[i], alpha=0.5)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
        ax.tick_params(axis='x', rotation=45)
        ax.ticklabel_format(style="plain", axis="y")

        ax.set_xlabel('Time', fontsize=font - 2)
        ax.set_ylabel('T1 (us)', fontsize=font - 2)
        ax.tick_params(axis='both', which='major', labelsize=8)

        if event_timestamps is not None:
            n_events = len(event_timestamps)
            event_labels = [None] * n_events if event_labels is None else event_labels
            event_colors = ["black"] * n_events if event_colors is None else event_colors
            event_linestyles = ["--"] * n_events if event_linestyles is None else event_linestyles

            if not (len(event_labels) == len(event_colors) == len(event_linestyles) == n_events):
                raise ValueError("All event argument lists must have the same length.")

            for timestamp, label, line_color, linestyle in zip(event_timestamps, event_labels, event_colors,
                                                               event_linestyles):
                if isinstance(timestamp, str):
                    timestamp = datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S")
                ax.axvline(timestamp, color=line_color, linestyle=linestyle, linewidth=2.0, alpha=0.8,
                           label=label if show_legends else None)


        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
        ax.tick_params(axis="x", rotation=45)

        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))

        if unique:
            ax.legend(
                unique.values(),
                unique.keys(),
                edgecolor="black",
                fontsize=12
            )

        #ax.legend(edgecolor='black')
        plt.tight_layout()
        plt.savefig(analysis_folder + 'T1_vals_single_plot.pdf', transparent=True, dpi=self.final_figure_quality)
        print('Plot saved to:', analysis_folder)
        plt.close()

    def plot_t1_histograms_with_active_reset(self, t1_vals, t1_vals_act_reset, n_resets=12, bins=20,out_dir=None):
        for q in range(self.number_of_qubits):
            reg = np.asarray(t1_vals[q], dtype=float)
            act = np.asarray(t1_vals_act_reset[q], dtype=float)

            reg = reg[np.isfinite(reg)]
            act = act[np.isfinite(act)]

            if len(reg) == 0 and len(act) == 0:
                print(f"No T1 data for Q{q + 1}, skipping.")
                continue

            if len(reg) > 0 and len(act) > 0:
                all_vals = np.concatenate([reg, act])
            elif len(reg) > 0:
                all_vals = reg
            else:
                all_vals = act

            hist_bins = np.histogram_bin_edges(all_vals, bins=bins)

            plt.figure(figsize=(8, 6))
            if len(reg) > 0:
                plt.hist(reg, bins=hist_bins, alpha=0.5,
                         label=f"Regular T1 (n={len(reg)}, median={np.median(reg):.2f} us)")
            if len(act) > 0:
                plt.hist(act, bins=hist_bins, alpha=0.5,
                         label=f"Active-reset T1 ({n_resets} corrections, n={len(act)}, median={np.median(act):.2f} us)")

            plt.xlabel("T1 (us)")
            plt.ylabel("Counts")
            plt.title(f"Q{q + 1} T1 Histogram Comparison")
            plt.legend()
            plt.tight_layout()

            if out_dir is None:
                out_dir = self.outerFolder_save_plots
            os.makedirs(out_dir, exist_ok=True)
            plt.savefig(os.path.join(out_dir, f"Q{q + 1}_T1_hist_regular_vs_act_reset_{n_resets}corr.pdf"))

    def plot_t1_methods_comparison_all_qubits(
            self, dates_qick, t1_vals_qick, rounds_qick, dates_offline, t1_vals_offline, rounds_offline,
            out_dir=None, show_legends=True, sharey=True, show_figs=True, save_figs=True, max_t1=None,
            title="T1: QICK Avg IQ vs Offline Avg IQ Shots"
    ):
        """
        Compare T1 values extracted from QICK-averaged IQ arrays and
        offline-averaged raw IQ shots, without QICKLab or thresholding.

        Measurements are matched by timestamp and round number to avoid
        misalignment due to independently applied quality cuts.

        Returns a dictionary keyed by qubit containing matched T1 values
        and comparison statistics.
        """

        if out_dir is None:
            out_dir = os.path.join(self.outerFolder_save_plots, "offline_vs_QICK_avg")
        if save_figs:
            os.makedirs(out_dir, exist_ok=True)

        comp = {}

        # ---------------- Figure settings ----------------
        font = 16
        ncols = 3
        nrows = int(np.ceil(self.number_of_qubits / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.5 * nrows),
                                 sharey=sharey, squeeze=False)
        axes = axes.flatten()
        fig.suptitle(title, fontsize=font)

        # ---------------- Compare each qubit ----------------
        for q in range(self.number_of_qubits):
            ax = axes[q]

            qick_vals = np.asarray(t1_vals_qick.get(q, []), dtype=float)
            qick_dates = dates_qick.get(q, [])
            qick_rounds = rounds_qick.get(q, [])

            offline_vals = np.asarray(t1_vals_offline.get(q, []), dtype=float)
            offline_dates = dates_offline.get(q, [])
            offline_rounds = rounds_offline.get(q, [])

            # ---------------- Validate array lengths ----------------
            if not (len(qick_vals) == len(qick_dates) == len(qick_rounds)):
                raise ValueError(f"Q{q + 1}: QICK values, dates and rounds have different lengths.")

            if not (len(offline_vals) == len(offline_dates) == len(offline_rounds)):
                raise ValueError(f"Q{q + 1}: Offline values, dates and rounds have different lengths.")

            # ---------------- Match datasets by timestamp and round ----------------
            qick_keys = [(str(date), int(rnd)) for date, rnd in zip(qick_dates, qick_rounds)]
            offline_keys = [(str(date), int(rnd)) for date, rnd in zip(offline_dates, offline_rounds)]

            if len(set(qick_keys)) != len(qick_keys):
                raise ValueError(f"Q{q + 1}: Duplicate QICK measurement keys.")

            if len(set(offline_keys)) != len(offline_keys):
                raise ValueError(f"Q{q + 1}: Duplicate offline measurement keys.")

            qick_lookup = dict(zip(qick_keys, qick_vals))
            offline_lookup = dict(zip(offline_keys, offline_vals))
            common_keys = sorted(set(qick_lookup.keys()) & set(offline_lookup.keys()))

            t1_q = np.asarray([qick_lookup[key] for key in common_keys], dtype=float)
            t1_o = np.asarray([offline_lookup[key] for key in common_keys], dtype=float)

            # ---------------- Additional quality cuts ----------------
            valid = np.isfinite(t1_q) & np.isfinite(t1_o) & (t1_q > 0) & (t1_o > 0)

            if max_t1 is not None:
                valid &= (t1_q <= max_t1) & (t1_o <= max_t1)

            t1_q = t1_q[valid]
            t1_o = t1_o[valid]
            matched_keys = [key for key, keep in zip(common_keys, valid) if keep]
            n = len(t1_q)

            # ---------------- Calculate comparison statistics ----------------
            delta = t1_o - t1_q  # Sign convention: Offline - QICK

            if n > 0:
                abs_delta = np.abs(delta)
                mean_delta = float(np.mean(delta))
                mean_abs_delta = float(np.mean(abs_delta))
                rms_delta = float(np.sqrt(np.mean(delta ** 2)))
                max_abs_delta = float(np.max(abs_delta))
                relative_delta = 100 * delta / t1_q
                max_abs_relative_delta = float(np.max(np.abs(relative_delta)))
                frac_offline_bigger = float(np.mean(delta > 0))
            else:
                mean_delta = np.nan
                mean_abs_delta = np.nan
                rms_delta = np.nan
                max_abs_delta = np.nan
                relative_delta = np.array([])
                max_abs_relative_delta = np.nan
                frac_offline_bigger = np.nan

            # ---------------- Store comparison results ----------------
            comp[q] = {
                "t1_qick": t1_q,
                "t1_offline": t1_o,
                "delta": delta,
                "abs_delta": np.abs(delta),
                "relative_delta": relative_delta,
                "mean_delta": mean_delta,
                "mean_abs_delta": mean_abs_delta,
                "rms_delta": rms_delta,
                "max_abs_delta": max_abs_delta,
                "max_abs_relative_delta": max_abs_relative_delta,
                "frac_offline_bigger": frac_offline_bigger,
                "n_qick": len(qick_vals),
                "n_offline": len(offline_vals),
                "n_matched": len(common_keys),
                "n_overlap": n,
                "n_unmatched_qick": len(qick_vals) - len(common_keys),
                "n_unmatched_offline": len(offline_vals) - len(common_keys),
                "n_removed_by_comparison_cuts": len(common_keys) - n,
                "dates": [key[0] for key in matched_keys],
                "rounds": [key[1] for key in matched_keys]
            }

            # ---------------- Plot ----------------
            if n > 0:
                x = np.arange(n)

                ax.plot(x, t1_q, "o-", color="tab:blue", markersize=6,
                        linewidth=1, label="QICK Avg IQ")
                ax.plot(x, t1_o, "s--", color="tab:orange", markersize=6,
                        linewidth=1, label="Offline Avg IQ Shots")

                # Display absolute differences to quantify agreement between methods
                ax.set_title(
                    f"Q{q + 1}, Max $|\\Delta T_1|$ = {max_abs_delta:.3g} $\\mu$s\n"
                    f"Mean $|\\Delta T_1|$ = {mean_abs_delta:.3g} $\\mu$s",
                    fontsize=font - 4
                )

            else:
                ax.set_title(f"Q{q + 1}, no matched data", fontsize=font - 4)
                ax.text(0.5, 0.5, "No matched data", transform=ax.transAxes, ha="center", va="center")

            ax.set_xlabel("Data Scan Number", fontsize=font + 2)
            ax.set_ylabel(r"$T_1$ ($\mu$s)", fontsize=font + 2)
            ax.tick_params(axis="both", labelsize=font + 2)
            ax.grid(alpha=0.3)

            # ---------------- Print statistics ----------------
            print(f"\n========== Q{q + 1} ==========")
            print(f"QICK datasets:               {len(qick_vals)}")
            print(f"Offline datasets:            {len(offline_vals)}")
            print(f"Matched datasets:            {len(common_keys)}")
            print(f"Datasets used:               {n}")
            print(f"Unmatched QICK datasets:     {comp[q]['n_unmatched_qick']}")
            print(f"Unmatched offline datasets:  {comp[q]['n_unmatched_offline']}")
            print(f"Removed by comparison cuts:  {comp[q]['n_removed_by_comparison_cuts']}")

            if n > 0:
                print(f"Mean difference:             {mean_delta:+.6g} us")
                print(f"Mean absolute difference:    {mean_abs_delta:.6g} us")
                print(f"RMS difference:              {rms_delta:.6g} us")
                print(f"Maximum absolute diff:       {max_abs_delta:.6g} us")
                print(f"Maximum relative diff:       {max_abs_relative_delta:.6g}%")
                print(f"Offline > QICK:              {100 * frac_offline_bigger:.2f}%")

        # ---------------- Remove unused axes ----------------
        for j in range(self.number_of_qubits, len(axes)):
            fig.delaxes(axes[j])

        # ---------------- Single shared figure legend ----------------
        legend_added = False

        if show_legends:
            for ax in axes[:self.number_of_qubits]:
                handles, labels = ax.get_legend_handles_labels()

                if handles:
                    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=font,
                               frameon=True, edgecolor="black", bbox_to_anchor=(0.5, 0.01))
                    legend_added = True
                    break

        fig.tight_layout(rect=[0, 0.08 if legend_added else 0, 1, 0.95])

        # ---------------- Save and show figure ----------------
        if save_figs:
            fname = os.path.join(out_dir, "T1_QICK_Avg_IQ_vs_Offline_Avg_IQ_Shots.png")
            fig.savefig(fname, dpi=self.final_figure_quality, bbox_inches="tight")
            print(f"\nComparison plot saved to: {fname}")

        if show_figs:
            plt.show()

        plt.close(fig)
        # ---------------- Absolute difference vs Data Scan Number ----------------
        fig_diff, axes_diff = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.5 * nrows),
                                           sharey=False, squeeze=False)
        axes_diff = axes_diff.flatten()

        fig_diff.suptitle("Absolute T1 Difference: Offline Avg IQ vs QICK Avg IQ", fontsize=font)

        colors = ['orange', 'blue', 'purple', 'green', 'brown', 'palevioletred']

        for q in range(self.number_of_qubits):
            ax = axes_diff[q]
            abs_delta = comp[q]["abs_delta"]
            mean_abs_delta = comp[q]["mean_abs_delta"]
            max_abs_delta = comp[q]["max_abs_delta"]

            if len(abs_delta) > 0:
                x = np.arange(len(abs_delta))

                ax.plot(x, abs_delta, "o-", color=colors[q % len(colors)],
                        markersize=4, linewidth=1, alpha=0.8)

                # Horizontal line indicating the mean absolute difference
                ax.axhline(mean_abs_delta, color="black", linestyle="--", linewidth=1.5,
                           label="Mean absolute difference")

                ax.set_title(f"Q{q + 1}, Max $|\\Delta T_1|$ = {max_abs_delta:.3g} $\\mu$s\n"
                             f"Mean $|\\Delta T_1|$ = {mean_abs_delta:.3g} $\\mu$s", fontsize=font - 4)

            else:
                ax.set_title(f"Q{q + 1}, no matched data", fontsize=font - 4)
                ax.text(0.5, 0.5, "No matched data", transform=ax.transAxes, ha="center", va="center")

            ax.set_xlabel("Data Scan Number", fontsize=font + 2)
            ax.set_ylabel(r"$|\Delta T_1|$ ($\mu$s)", fontsize=font + 2)
            ax.tick_params(axis="both", labelsize=font + 2)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.3)

        # ---------------- Remove unused axes ----------------
        for j in range(self.number_of_qubits, len(axes_diff)):
            fig_diff.delaxes(axes_diff[j])

        # ---------------- Single shared legend ----------------
        legend_added = False

        if show_legends:
            for ax in axes_diff[:self.number_of_qubits]:
                handles, labels = ax.get_legend_handles_labels()
                if handles:
                    fig_diff.legend(handles, labels, loc="lower center", fontsize=font,
                                    frameon=True, edgecolor="black", bbox_to_anchor=(0.5, 0.01))
                    legend_added = True
                    break

        fig_diff.tight_layout(rect=[0, 0.08 if legend_added else 0, 1, 0.95])

        # ---------------- Save and show figure ----------------
        if save_figs:
            fname_diff = os.path.join(out_dir, "T1_QICK_vs_Offline_Absolute_Difference.png")
            fig_diff.savefig(fname_diff, dpi=self.final_figure_quality, bbox_inches="tight")
            print(f"\nAbsolute difference plot saved to: {fname_diff}")

        if show_figs:
            plt.show()

        plt.close(fig_diff)
        return comp

    def plot_relative_error_histograms(
            self,
            runs,
            vals_by_run,
            errs_by_run,
            metric="T1",
            bins=50,
            relative_error_cut=None,
            xlim=None,
            use_global_yaxis=False,
            log_y=False,
            show_figs=True,
            save_figs=True,
            show_median=False,
            show_cut=False
    ):
        analysis_folder = os.path.join(self.outerFolder_save_plots, "relative_err_hist")
        self.create_folder_if_not_exists(analysis_folder)

        font = 16
        colors = ['orange', 'blue', 'purple', 'green', 'brown', 'palevioletred']

        metric_labels = {
            "T1": r"$T_1$",
            "T2R": r"$T_2^{\mathrm{Ramsey}}$",
            "T2E": r"$T_2^{\mathrm{Echo}}$"
        }
        metric_label = metric_labels.get(metric, metric)

        relative_errs_by_run = {}

        for run_number in runs:

            if run_number not in vals_by_run or run_number not in errs_by_run:
                print(f"Run {run_number}: No {metric} data found.")
                continue

            relative_errs_by_run[run_number] = {}

            # ---------------- Calculate relative errors ----------------
            for q in range(self.number_of_qubits):

                try:
                    vals = np.asarray(vals_by_run[run_number][q], dtype=float).flatten()
                    errs = np.asarray(errs_by_run[run_number][q], dtype=float).flatten()
                except (KeyError, IndexError):
                    relative_errs_by_run[run_number][q] = np.array([])
                    continue

                if len(vals) != len(errs):
                    print(f"Run {run_number}, Qubit {q + 1}: Values and errors have different lengths.")
                    relative_errs_by_run[run_number][q] = np.array([])
                    continue

                valid = (
                        np.isfinite(vals) &
                        np.isfinite(errs) &
                        (vals > 0) &
                        (errs >= 0)
                )

                relative_errs = 100 * errs[valid] / vals[valid]
                relative_errs = relative_errs[np.isfinite(relative_errs)]

                relative_errs_by_run[run_number][q] = relative_errs

            # ---------------- Common histogram bins ----------------
            valid_arrays = [
                arr for arr in relative_errs_by_run[run_number].values()
                if len(arr) > 0
            ]

            if not valid_arrays:
                print(f"Run {run_number}: No valid relative errors.")
                continue

            all_relative_errs = np.concatenate(valid_arrays)

            # ---------------- Adaptive x-axis range ----------------
            if xlim is None:
                hist_min = 0
                hist_max = np.max(all_relative_errs)

                if show_cut and relative_error_cut is not None:
                    hist_max = max(hist_max, relative_error_cut)

                # Add 5% padding
                hist_max = hist_max * 1.05 if hist_max > 0 else 1
            else:
                hist_min, hist_max = xlim

            bin_edges = np.linspace(hist_min, hist_max, bins + 1)

            # ---------------- Create figure ----------------
            fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True,
                                     sharey=use_global_yaxis)

            run_label = "9c" if run_number == 9.2 else run_number

            fig.suptitle(
                f"{metric_label} Relative Fit Error Distributions, Run {run_label}",
                fontsize=font + 4
            )

            for q, ax in enumerate(axes.flatten()):

                relative_errs = relative_errs_by_run[run_number].get(q, np.array([]))

                ax.set_title(f"Qubit {q + 1}", fontsize=font)
                ax.tick_params(axis='both', labelsize=font - 2)
                ax.set_xlim(hist_min, hist_max)

                if len(relative_errs) == 0:
                    ax.text(0.5, 0.5, "No valid data",
                            transform=ax.transAxes, ha='center', va='center',
                            fontsize=font)
                    continue

                ax.hist(relative_errs, bins=bin_edges, color=colors[q],
                        edgecolor='black', linewidth=0.6, alpha=0.75)

                stats_text = f"N = {len(relative_errs)}"

                # ---------------- Optional median relative error ----------------
                if show_median:
                    median_err = np.median(relative_errs)

                    ax.axvline(median_err, color='black', linestyle=':',
                               linewidth=1.8, label=f"Median rel. err: {median_err:.2f}%")

                # ---------------- Optional proposed quality cut ----------------
                if show_cut and relative_error_cut is not None:
                    ax.axvline(relative_error_cut, color='red', linestyle='--',
                               linewidth=2, label=f"Proposed cut: {relative_error_cut}%")

                    n_rejected = np.sum(relative_errs > relative_error_cut)
                    pct_rejected = 100 * n_rejected / len(relative_errs)

                    stats_text += (
                        f"\nRejected: {n_rejected}"
                        f"\nRejected: {pct_rejected:.2f}%"
                    )

                # ---------------- Data outside displayed range ----------------
                n_outside = np.sum(
                    (relative_errs < hist_min) | (relative_errs > hist_max)
                )

                if n_outside > 0:
                    stats_text += f"\nOutside range: {n_outside}"

                ax.text(0.97, 0.95, stats_text, transform=ax.transAxes,
                        ha='right', va='top', fontsize=font - 3,
                        bbox=dict(facecolor='white', edgecolor='gray', alpha=0.9))

                if log_y:
                    ax.set_yscale('log')

                # Only display legend if there are labeled elements
                handles, labels = ax.get_legend_handles_labels()

                if handles:
                    ax.legend(loc='upper left', fontsize=font - 4)

                ax.grid(axis='y', alpha=0.2)

            fig.supxlabel("Relative Fit Error (%)", fontsize=font + 2)
            fig.supylabel("Counts", fontsize=font + 2)

            plt.tight_layout(rect=[0.03, 0.03, 1, 0.94])

            if save_figs:
                fig.savefig(
                    os.path.join(
                        analysis_folder,
                        f"run{run_label}_{metric}_relative_error_histograms.pdf"
                    ),
                    bbox_inches='tight'
                )

            if show_figs:
                plt.show()

            plt.close(fig)

        return relative_errs_by_run

    def plot_allan_deviation(self, date_times, vals, show_legends, label="T1"):

        analysis_folder = f"/data/QICK_data/{self.run_name}/benchmark_analysis_plots/"
        self.create_folder_if_not_exists(analysis_folder)
        analysis_folder = f"/data/QICK_data/{self.run_name}/benchmark_analysis_plots/allan_stats/"
        self.create_folder_if_not_exists(analysis_folder)

        font = 14
        fig, axes = plt.subplots(2, 3, figsize=(12, 8), sharex=False, sharey=False)
        fig.suptitle(f'Overlapping Allan Deviation of {label} Fluctuations', fontsize=font)
        axes = axes.flatten()

        colors = ['orange', 'blue', 'purple', 'green', 'brown', 'pink']
        titles = [f"Qubit {i + 1}" for i in range(self.number_of_qubits)]

        # -----------------------------------------------------------------------
        # 2) For each qubit, sort data by timestamp, compute Oadev, and plot
        # -----------------------------------------------------------------------
        for i, ax in enumerate(axes):
            # Hide extra subplots if you have fewer than 6 qubits
            if i >= self.number_of_qubits:
                ax.set_visible(False)
                continue

            ax.set_title(titles[i], fontsize=font)

            # Extract this qubit's data
            datetime_strings = date_times[i]  # list of "YYYY-MM-DD HH:MM:SS"
            data = vals[i]

            # Convert to datetime objects
            dt_objs = [datetime.strptime(s, "%Y-%m-%d %H:%M:%S") for s in datetime_strings]

            # Sort (ascending) by time
            combined = list(zip(dt_objs, data))
            combined.sort(key=lambda x: x[0])  # sort by datetime
            sorted_times, sorted_vals = zip(*combined)

            # Convert times -> seconds since first measurement
            t0 = sorted_times[0]
            time_sec = np.array([(t - t0).total_seconds() for t in sorted_times])
            vals_array = np.array(sorted_vals, dtype=float)

            # If you only have a single point, skip
            if len(time_sec) <= 1:
                ax.text(0.5, 0.5, "Not enough points", ha='center', va='center', transform=ax.transAxes)
                continue

            # Approx. average sample rate for Oadev
            avg_dt = np.mean(np.diff(time_sec))
            if avg_dt <= 0:
                avg_dt = 1.0
            rate = 1.0 / avg_dt

            # Compute overlapping Allan deviation
            # Use 'freq' data_type since label is not a phase measure.
            # We'll auto-select tau points with taus='decade' or you could supply np.logspace(...).
            taus_out, ad, ade, ns = allantools.oadev(
                vals_array,
                rate=rate,
                data_type='freq',
                taus='decade'
            )

            # Plot on log axes to mimic a standard Allan plot
            ax.set_xscale('log')
            ax.set_yscale('log')

            ax.plot(taus_out, ad, marker='o', color=colors[i], label=f"Qubit {i + 1}")

            # Optional: plot error bars
            ax.errorbar(taus_out, ad, yerr=ade, fmt='o', color=colors[i])

            if show_legends:
                ax.legend(loc='best', edgecolor='black')

            ax.set_xlabel(r"$\tau$ (s)", fontsize=font - 2)
            ax.set_ylabel(rf"$\sigma_{{{label}}}(\tau)$ (µs)", fontsize=font - 2)
            ax.tick_params(axis='both', which='major', labelsize=8)

        plt.tight_layout()
        plt.savefig(analysis_folder + f'{label}_allan_deviation.pdf', transparent=True, dpi=self.final_figure_quality)
        plt.close(fig)


class OfflineAcquireReplica:
    """
    Offline mirror of QICK Averager acquire() math WITHOUT thresholding:
      avg over reps -> divide by ro length -> subtract IQ offset -> sum over rounds -> /soft_avgs
    Returns (I_final, Q_final) each shape (N_steps,).

    This version reads necessary per-readout info (decimated MHz, iq_offset_effective)
    from a saved soccfg text dump created by your helper script.
    """

    # -------------------- init --------------------
    def __init__(self, remove_offset=True, length_norm=True, progress=True, edge_counting = False):
        self.remove_offset = bool(remove_offset)
        self.length_norm   = bool(length_norm)
        self.progress      = bool(progress)
        self.edge_counting = bool(edge_counting)

        # No live soccfg used anymore; store a parsed dump instead
        self._dump_readouts = {}   # ro_ch -> {"decimated_MHz": float, "iq_offset_effective": float}

        # QICK-like fields (kept for downstream logic)
        self.ro_chs = OrderedDict()
        self.gen_chs = OrderedDict()
        self.loop_dims = None
        self.avg_level = None
        self.reads_per_shot = None
        self.counter_addr = None

        # cached dims/params
        self._N_steps   = None
        self._reps      = None
        self._rounds    = None
        self._ro_cycles = None
        self._iq_offset = None     # effective offset
        self._ro_index  = None     # readout channel index for this qubit

    # -------------------- helpers --------------------
    def _safe_eval_cfg(self, cfg_str):
        s = re.sub(r"<qick\.asm_v2\.QickParam object at 0x[0-9a-fA-F]+>", "None", cfg_str)
        s = re.sub(r"np\.float64\(\s*([^)]+)\s*\)", r"float(\1)", s)
        safe_globals = {"np": np, "array": np.array, "float": float, "__builtins__": {}}
        return eval(s, safe_globals)

    def _ensure_rounds_axis(self, A, *, N, rounds, reps):
        """
        Return A shaped as (rounds, N, reps). Accepts many 1D/2D/3D variants.
        """
        A = np.asarray(A)

        if A.ndim == 3:
            r, n, rr = A.shape
            if n != N:
                raise ValueError(f"3D shots second dim {n} != N {N}")
            if rr != reps:
                print(f"[warn] 3D shots reps={rr} != cfg reps={reps}; using shots value.")
                print("expt config params don't get updated during experiments, this is a known bug, only syst configs do.")
                self._reps = rr
            if r != rounds:
                print(f"[warn] 3D shots rounds={r} != cfg rounds={rounds}; using shots value.")
                self._rounds = r
            return A

        if A.ndim == 2:
            r0, r1 = A.shape
            # (N, reps)
            if r0 == N and r1 == reps:
                return A[None, ...]  # (1, N, reps)
            # (reps, N)
            if r0 == reps and r1 == N:
                return A.T[None, ...]  # (1, N, reps)
            # (rounds*N, reps)
            if (r0 % N) == 0 and r1 == reps:
                rcalc = r0 // N
                return A.reshape(rcalc, N, reps)
            # (N, rounds*reps)
            if (r1 % reps) == 0 and r0 == N:
                rcalc = r1 // reps
                return A.reshape(1, N, reps) if rcalc == 1 else A.reshape(rcalc, N, reps)

            raise ValueError(f"Unexpected 2D shape {A.shape} for N={N}, reps={reps}, rounds={rounds}")

        if A.ndim == 1:
            total = A.size
            if total == N * reps:
                return A.reshape(1, N, reps)
            if total == N:
                # already per-step averaged; treat as reps=1, rounds=1
                return A.reshape(1, N, 1)
            raise ValueError(f"1D shots length {total} not compatible with N={N}, reps={reps}")

        raise ValueError(f"Shots must be 1D/2D/3D, got {A.ndim}D {A.shape}")

    def _extract_t1_dims(self, exp_cfg):
        def _as_int(x):
            try: return int(x)
            except Exception: return int(float(str(x)))
        T1 = exp_cfg['T1_ge']
        steps  = (T1.get('steps') or T1.get('n_steps') or T1.get('n_expts'))
        reps   = (T1.get('reps')  or T1.get('nreps'))
        rounds = (T1.get('rounds') or T1.get('soft_avgs'))
        if steps is None or reps is None or rounds is None:
            raise ValueError("Experiment config missing steps/reps/rounds for T1_ge.")
        return _as_int(steps), _as_int(reps), _as_int(rounds)

    # -------------------- dump parsing --------------------
    def _parse_soccfg_dump(self, text):
        """
        Parse the soccfg dump text to fill self._dump_readouts with:
          ro_ch -> {"decimated_MHz": float, "iq_offset_effective": float}
        We parse from two places:
          1) [FULL PRINT OUTPUT OF SOCCFG] block: lines like
             "<ch>: ... decimated=38.400 MHz"
          2) [READOUT CHANNEL DIAGNOSTICS] block: lines like
             "--- Readout Channel <ch> ---" + "iq_offset_effective: <val>"
        """
        self._dump_readouts = {}

        # 1) decimated MHz lines from full print
        #    e.g.: "2:  axis_pfb_readout_v4 - ... decimated=38.400 MHz"
        for m in re.finditer(r"^\s*(\d+):\s*axis_.*readout.*?decimated\s*=\s*([0-9.]+)\s*MHz",
                             text, flags=re.MULTILINE):
            ch = int(m.group(1))
            dec = float(m.group(2))
            self._dump_readouts.setdefault(ch, {})["decimated_MHz"] = dec

        # 2) diagnostics block for effective offset per channel
        diag_blocks = re.split(r"\n\s*\[READOUT CHANNEL DIAGNOSTICS\]\s*\n", text, maxsplit=1)
        if len(diag_blocks) == 2:
            diagnostics_text = diag_blocks[1]

            # iterate per-channel block
            for m in re.finditer(r"---\s*Readout Channel\s+(\d+)\s*---\s*([\s\S]*?)(?=(?:---\s*Readout Channel|\Z))",
                                 diagnostics_text):
                ch = int(m.group(1))
                body = m.group(2)

                # decimated_MHz_exact
                mm = re.search(r"decimated_MHz_exact:\s*([0-9.]+)", body)
                if mm:
                    self._dump_readouts.setdefault(ch, {})["decimated_MHz_exact"] = float(mm.group(1))

                # iq_offset_effective
                mm = re.search(r"iq_offset_effective:\s*([\-0-9.]+)", body)
                if mm:
                    self._dump_readouts.setdefault(ch, {})["iq_offset_effective"] = float(mm.group(1))

        # Defaults if fields missing
        for ch, d in list(self._dump_readouts.items()):
            if "decimated_MHz_exact" not in d and "decimated_MHz" not in d:
                d["decimated_MHz"] = 307.2  # fallback for old dumps
                print(f"[warn] no decimated_MHz(_exact) found for ro_ch {ch}; defaulting to 307.2")
            if "iq_offset_effective" not in d:
                d["iq_offset_effective"] = 0.0

    def _to_float(self,val):
        # handles numbers or strings like "38.4", "38.4 MHz", etc.
        s = str(val)
        import re
        m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
        if not m:
            raise ValueError(f"Cannot parse float from {val!r}")
        return float(m.group(0))
    # -------------------- compute norm & offset (from dump only) --------------------
    def _compute_ro_norm_and_offset_from_dump(self, *, syst_cfg, qubit_index):
        """
        Use parsed dump + per-qubit res_length from syst_cfg to reproduce QICK math:
          ro_length_cycles = trunc(res_length_us * decimated_MHz)
          iq_offset_effective from diagnostics
        """
        qidx = int(qubit_index)

        # ro_ch can be scalar or list
        ro_ch_field = syst_cfg['ro_ch']
        ro_ch_for_q = int(ro_ch_field[qidx]) if isinstance(ro_ch_field, (list, tuple)) else int(ro_ch_field)

        # res_length can be scalar or list (some setups vary per qubit)
        res_len_field = (syst_cfg.get('res_length') or syst_cfg.get('res_len') or syst_cfg.get('read_length'))
        if res_len_field is None:
            raise KeyError("System config missing 'res_length' (or alias).")
        res_len_us = float(res_len_field[qidx] if isinstance(res_len_field, (list, tuple)) else res_len_field)

        # decimated rate & effective IQ offset from the soccfg dump you already parse
        info = self._dump_readouts.get(ro_ch_for_q, {})

        # Prefer exact if present; otherwise fall back to decimated_MHz.
        if "decimated_MHz_exact" in info:
            dec_mhz = self._to_float(info["decimated_MHz_exact"])
        else:
            if "decimated_MHz" not in info:
                raise KeyError(
                    f"Neither 'decimated_MHz_exact' nor 'decimated_MHz' found for ro_ch={ro_ch_for_q}. "
                    f"Available keys: {list(info.keys())}"
                )
            dec_mhz = self._to_float(info["decimated_MHz"])

        offset_eff = float(info.get("iq_offset_effective", 0.0))

        # EXACTLY how QICK derives buffer length: trunc(us * MHz)
        ro_cycles = int(np.trunc(res_len_us * dec_mhz))
        return ro_cycles, offset_eff, ro_ch_for_q

    def to_int(self, val, scale, quantize=1, parname=None, trunc=False):
        """Convert a parameter value from user units to ASM units.
        Normally this means converting from float to int.
        For the v2 tProcessor this can also convert QickParam to QickRawParam.
        To avoid overflow, values are rounded towards zero using np.trunc().

        Parameters
        ----------
        val : float or QickParam
            parameter value or sweep range
        scale : float
            conversion factor
        quantize : int
            rounding step for ASM value
        parname : str
            parameter type - only for sweeps
        trunc : bool
            round towards zero using np.trunc(), instead of to closest integer using np.round()

        Returns
        -------
        int or QickRawParam
            ASM value
        """
        if hasattr(val, 'to_int'):
            return val.to_int(scale, quantize=quantize, parname=parname, trunc=trunc)
        else:
            if trunc:
                return int(quantize * np.trunc(val * scale / quantize))
            else:
                return int(quantize * np.round(val * scale / quantize))

    # -------------------- setup --------------------
    def setup_offline_from_strings(self, exp_config_str, syst_config_str, soccfg_dump_path, qubit_index):
        """
        exp_config_str: repr(string) of exp cfg
        syst_config_str: repr(string) of system cfg
        soccfg_dump_path: path to the saved dump .txt
        qubit_index: int
        """
        exp_cfg  = self._safe_eval_cfg(exp_config_str)
        syst_cfg = self._safe_eval_cfg(syst_config_str)

        # Parse dump once
        with open(soccfg_dump_path, "r") as f:
            dump_text = f.read()
        self._parse_soccfg_dump(dump_text)

        # Dimensions
        steps, reps, rounds = self._extract_t1_dims(exp_cfg)
        self._N_steps = steps
        self._reps    = reps
        self._rounds  = rounds

        # Norm + offset from dump only
        ro_cycles, iq_offset, ro_ch_for_q = self._compute_ro_norm_and_offset_from_dump(
            syst_cfg=syst_cfg, qubit_index=qubit_index
        )
        self._ro_cycles = ro_cycles
        self._iq_offset = iq_offset
        self._ro_index  = ro_ch_for_q

        # Mirror QICK bookkeeping (edge_counting=False like your run-8 baseline)
        self.ro_chs = OrderedDict({
            ro_ch_for_q: {
                'length': int(ro_cycles),
                'trigs': 1,
                'edge_counting': self.edge_counting,
                # minimal "ro_config" that carries effective offset (so _ro_offset_qick can use it)
                'ro_config': {'iq_offset_effective': float(iq_offset)}
            }
        })
        self.loop_dims      = [self._reps, self._N_steps]
        self.avg_level      = 0
        self.reads_per_shot = [1]

    def _choose_steps_reps(self, flat, steps, reps):
        # Candidate A: assume saved as (steps, reps)
        A = flat.reshape(steps, reps)
        # Candidate B: assume saved as (reps, steps) -> transpose to (steps, reps)
        B = flat.reshape(reps, steps).T
        # Heuristic: the correct orientation should have larger variation across steps
        sA = A.mean(axis=1).std()
        sB = B.mean(axis=1).std()
        return A if sA >= sB else B

    def coerce_to_rounds_N_reps(self, A, steps, reps):
        A = np.asarray(A)

        if A.ndim == 3:
            return A

        if A.ndim == 2:
            r0, r1 = A.shape
            # exact matches
            if r0 == steps and r1 == reps:
                return A[None, ...]  # (1, steps, reps)
            if r0 == reps and r1 == steps:
                return A.T[None, ...]  # (1, steps, reps)
            # ambiguous: try to infer (flatten and choose)
            if r0 * r1 == steps * reps:
                C = self._choose_steps_reps(A.ravel(), steps, reps)
                return C[None, ...]
            raise ValueError(f"Unexpected 2D shape {A.shape} for steps={steps}, reps={reps}")

        if A.ndim == 1:
            total = A.size
            if total == steps * reps:
                C = self._choose_steps_reps(A, steps, reps)
                return C[None, ...]  # (1, steps, reps)
            if total == steps:
                return A.reshape(1, steps, 1)  # already per-step mean
            raise ValueError(f"1D shots length {total} not compatible with steps={steps}, reps={reps}")

        raise ValueError(f"Shots must be 1D/2D/3D, got {A.ndim}D {A.shape}")

    # -------------------- averaging kernel --------------------
    def _ro_offset_qick(self, ro_ch, chcfg):
        """
        Use the effective offset we stored in ro_config.
        No doubling logic here (already done when generating the dump).
        """
        try:
            if chcfg and 'iq_offset_effective' in chcfg:
                return float(chcfg['iq_offset_effective'])
        except Exception:
            pass
        return 0.0

    def _average_buf_qick(self, d_reps, reads_per_shot, *, length_norm=True, remove_offset=True):
        avg_d = []
        for i_ch, (ch, ro) in enumerate(self.ro_chs.items()):
            summed_int = np.add.reduce(d_reps[i_ch], axis=self.avg_level, dtype=np.int64)
            avg = summed_int.astype(np.float64) / float(self.loop_dims[self.avg_level])

            if length_norm and not ro['edge_counting']:
                avg = avg / float(ro['length'])

            if remove_offset:
                off = self._ro_offset_qick(ch, ro.get('ro_config'))
                avg[..., 0] -= off  # I
                avg[..., 1] -= off  # Q

            avg_d.append(np.moveaxis(avg, -2, 0))  # -> (1, steps, 2)
        return avg_d

    # -------------------- public: acquire offline --------------------
    def acquire_offline(self, Ishots, Qshots, *, soft_avgs=None, per_pt_errs=False):
        """
        Inputs:
          Ishots, Qshots shaped like (rounds, N, reps) or flattenable to that.
          per_pt_errs : bool
          If True, also return per-point standard error over rounds
          for the final I and Q traces.

        Output:
          (I_final, Q_final) each shape (N,)
        """
        if any(x is None for x in (self._N_steps, self._reps, self._rounds, self._ro_cycles)):
            raise RuntimeError("Call setup_offline_from_strings(...) first.")

        if soft_avgs is None:
            soft_avgs = self._rounds

        I3 = self._ensure_rounds_axis(Ishots, N=self._N_steps, rounds=self._rounds, reps=self._reps)
        Q3 = self._ensure_rounds_axis(Qshots, N=self._N_steps, rounds=self._rounds, reps=self._reps)

        # collect per-round averages so we can also compute SEM over rounds
        round_avgs = []  # each element: (steps, 2) [I,Q]

        # accumulate per-round like QICK does, using the same averaging kernel
        summed = None
        for r in range(self._rounds):
            # pack this round like acc_buf: (reps, steps, 1, 2)# Normalize raw ADC counts to QICK's floating-point "a.u." scale
            I_round = I3[r]  # (N, reps)
            Q_round = Q3[r]
            packed = np.zeros((self._reps, self._N_steps, 1, 2), dtype=np.int64)
            packed[..., 0, 0] = I_round.T  # (reps, steps)
            packed[..., 0, 1] = Q_round.T

            round_avg_list = self._average_buf_qick([packed], self.reads_per_shot,
                                                    length_norm=self.length_norm,
                                                    remove_offset=self.remove_offset)
            # round_avg_list[0] has shape (1, steps, 2)
            round_avg = round_avg_list[0][0]  # (steps, 2)

            if summed is None:
                summed = round_avg.copy()
            else:
                summed += round_avg

        summed /= float(soft_avgs)  # software average, like QICK

        I_final = summed[:, 0]  # (N,)
        Q_final = summed[:, 1]

        # ---------- NEW: optional per-point errors over rounds ----------
        if per_pt_errs:
            if soft_avgs == 1:
                raw_I = I3[0]  # (steps, reps)
                raw_Q = Q3[0]
                n_reps = raw_I.shape[1]

                if n_reps > 1:
                    raw_I_std = raw_I.std(axis=1, ddof=1) / np.sqrt(n_reps)
                    raw_Q_std = raw_Q.std(axis=1, ddof=1) / np.sqrt(n_reps)

                    scale = 1.0 / float(self._ro_cycles)  # this is the only factor that affects the errs scaling

                    I_errs = raw_I_std * scale
                    Q_errs = raw_Q_std * scale

                else:
                    I_errs = np.zeros_like(I_final)
                    Q_errs = np.zeros_like(Q_final)

            else:
                print('The code has not been set up to return per-point errors for datasets with soft_avgs > 1.')
                I_errs = None
                Q_errs = None
        else:
            I_errs = None
            Q_errs = None

        return I_final, Q_final, I_errs, Q_errs