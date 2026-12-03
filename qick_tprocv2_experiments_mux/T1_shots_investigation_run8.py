import sys
import os
sys.path.append(os.path.abspath("/home/quietuser/Documents/GitHub/tprocv2_demos/qick_tprocv2_experiments_mux/"))
from analysis_006_T1_vs_time_plots import T1VsTime
from analysis_009_T1_hist_cumul_err_plots import T1HistCumulErrPlots
from analysis_001_plot_all_RR_h5 import PlotAllRR
from expt_config import expt_cfg, list_of_all_qubits, tot_num_of_qubits, FRIDGE
from analysis_t1_qicklab_vs_offlineQick_funcs import comp_t1_methods_allQs_offline_vs_qicklab, run_qicklab_t1_all_qubits, run_t1_comparison_offline_vs_qick_avg

###################################################### Set These #######################################################
save_figs = True
fit_saved = True
show_legends = False
signal = 'None'
run_number = 8
num_of_qubits = 6
figure_quality = 100 #ramp this up to like 500 for presentation plots
final_figure_quality = 600

FRIDGE = "QUIET"
run_notes = ('Added IR shielding, better cryo terminators, thermalizing with 0dB attenuator ') #please make it brief for the plot
use_png_timestamps = False

# Note: to run t1_qicklab_vs_offline_shots, you don't need load_t1_data_tprocv2, it internally runs it for the comparison
# load_t1_data_tprocv2 is used for making histograms or T1 vs time plots
t1_analysis_flags = {"load_t1_data_tprocv2": False, "Qicklab_T1_processing_allQs": False, "plot_RR_data": False, "t1_vs_time_plots": False, "t1_hists": False,
                     "t1_qicklab_vs_offline_shots": False, "t1_offline_shots_vs_QICK_Avg": True}

if run_number == 8:
    process_shots_t1ge = True
    per_pt_errs_t1 = True
    run_name = "run8/6transmon/round_robin"
    data_path = f"/exp/cosmiq/data/QUIET/QICK_data/{run_name}"  # CEPH
    plots_path = "/home/acolonce/Documents/analysis/coherence/t1_shots_analysis"  # cosmiqserver01

    # all of run 8 data
    top_folder_dates = [
        "AB_Paper_Data_24hrs/2025-10-19_11-09-32",  # only T1 shots, no T1 QICK-averaged IQ data
        "AB_Paper_Data_24hrs/2025-10-19_12-05-25",  # only T1 shots, no T1 QICK-averaged IQ data
        "AB_Paper_Data_24hrs/2025-10-19_19-43-00",  # only T1 shots, no T1 QICK-averaged IQ data
        "AB_Paper_Data_24hrs/2025-10-19_20-25-18",  # only T1 shots, no T1 QICK-averaged IQ data
        "AB_Paper_Data_24hrs/2025-10-20_12-10-19",  # only T1 shots, no T1 QICK-averaged IQ data

        "ABpaperdata2ndbatch_21dB_DACatten_Q1to5/2025-10-23_00-49-28",  # only T1 shots, no T1 QICK-averaged IQ data

        "ABpaperdata3rdbatch_21dB_DACatten_Q1to5/2025-10-23_14-47-22",  # only T1 shots, no T1 QICK-averaged IQ data
        # "ABpaperdata3rdbatch_21dB_DACatten_Q1to5_not1shots/2025-10-24_01-41-30",  # no T1 shots saved, only QICK averaged IQ data. Leave commented out if you want to analyze shots only
        "ABpaperdata3rdbatch_21dB_DACatten_Q1to5_t1shots_optional/2025-10-24_13-58-37",
        # From this point forward, both T1 shots and averaged IQ arrays were saved
        "ABpaperdata3rdbatch_21dB_DACatten_Q6_t1shots_optional/2025-10-27_14-15-40",
        "ABpaperdata3rdbatch_21dB_DACatten_Q6_t1shots_optional/2025-10-27_14-24-29",
        "ABpaperdata3rdbatch_21dB_DACatten_Q1to6_t1shots_optional/2025-10-27_22-04-57",

        "ABpaperdata_21dB_DACatten_Q1to6_t1shots_optional_newopt/2025-10-28_21-57-47",
        "ABpaperdata_21dB_DACatten_Q1to6_t1shots_optional_newopt/2025-10-29_18-38-25",
        "ABpaperdata_21dB_DACatten_Q1to6_t1shots_optional_newopt/2025-10-29_23-48-45",

        "18dB_DAC_testdata_allQs_exceptQ4/2025-10-31_01-54-57",

        "19dB_DAC_testdata_allQs/2025-10-31_20-40-11",
        "19dB_DAC_testdata_allQs/2025-11-01_12-54-55",
    ]

    # All run 8 qubit temperature sweep data except the 200mK dataset bc no qubits visible
    # top_folder_dates = [
    #     "temperature_sweep_run8_25dBDAC_onechan_day1/2025-11-18_08-39-37",
    #     "temperature_sweep_run8_25dBDAC_onechan_day1/2025-11-18_09-02-01",
    #     "temperature_sweep_run8_25dBDAC_onechan_day1/2025-11-18_12-40-59",
    #     "temperature_sweep_run8_25dBDAC_onechan_day1/2025-11-18_14-26-01",
    #     "temperature_sweep_run8_25dBDAC_onechan_day1/2025-11-18_14-48-11",
    #
    #     "temperature_sweep_run8_25dBDAC_onechan_day2/2025-11-19_08-04-25",
    #     "temperature_sweep_run8_25dBDAC_onechan_day2/2025-11-19_11-00-00",
    #     "temperature_sweep_run8_25dBDAC_onechan_day2/2025-11-19_11-27-04",
    #
    #     "temperature_sweep_run8_25dBDAC_onechan_day3/2025-11-20_07-31-49",
    #
    #     "temp_sweep_run8_25dBDAC_onechan_day4_175mK/2025-11-21_08-01-57",
    #     "temp_sweep_run8_25dBDAC_onechan_day4_175mK/2025-11-21_08-33-09",
    #     "temp_sweep_run8_25dBDAC_onechan_day4_175mK/2025-11-21_08-45-17",
    #     "temp_sweep_run8_25dBDAC_onechan_day4_175mK/2025-11-21_08-54-05"]

############################################### Get all data #########################################################
if t1_analysis_flags["load_t1_data_tprocv2"]:
    t1_vs_time = T1VsTime(plots_path, figure_quality, final_figure_quality, tot_num_of_qubits,
                         top_folder_dates, save_figs, fit_saved, signal, run_name, FRIDGE,
                         run_number, per_pt_errs=per_pt_errs_t1)

    if process_shots_t1ge:
        if per_pt_errs_t1:
            print("Analyzing T1 data using tprocv2 functions. Processing shots and returning per-point errs too.")
        else:
            print("Analyzing T1 data using tprocv2 functions. Processing shots without per-point errs.")

        date_times_t1, t1_vals, t1_fit_err, I_per_pt_errs, Q_per_pt_errs, res_lengths, rounds_t1 = t1_vs_time.run(
            return_errs=True, exp_extension="_ge", process_shots=True,
            return_rnds=True, use_png_timestamps=use_png_timestamps)

        if not per_pt_errs_t1:
            I_per_pt_errs, Q_per_pt_errs = None, None

        offline_tuple = (date_times_t1, t1_vals, t1_fit_err, I_per_pt_errs, Q_per_pt_errs)

    else:
        print("Analyzing T1 data using tprocv2 functions. Processing QICK Avg IQ data, not shots.")

        date_times_t1, t1_vals, t1_fit_err, res_lengths, rounds_t1 = t1_vs_time.run(
            return_errs=True, exp_extension="_ge", process_shots=False,
            return_rnds=True, use_png_timestamps=use_png_timestamps)

        I_per_pt_errs, Q_per_pt_errs = None, None
        offline_tuple = None

########################################  Plot All Individual Data Plots ###########################################
# from tprocv2_demos.qick_tprocv2_experiments_mux.socProxy import makeProxy
# soc, soccfg = makeProxy()
# print(soccfg)

if t1_analysis_flags["plot_RR_data"]:
    date = "2025-10-27_22-04-57"  #only plot all of the data for one date at a time because there is a lot
    unique_folder_path = r"C:\Users\Arianna\Documents\Grad\Research\CosmicQ\QUIET\run8\ABpaperdata3rdbatch_21dB_DACatten_Q1to6_t1shots_optional/replotted_RR_data/2025-10-27_22-04-57/t1_ge/shots_method/"
        # f"/data/QICK_data/run8/6transmon/replotted_RR_data/{date}/shots_method/" # only used when plot_rabis_Qtemps = True or for load_t1_shots_vs_avgIQ_arrays()
    outerFolder = r"C:\Users\Arianna\Documents\Grad\Research\CosmicQ\QUIET\run8\ABpaperdata3rdbatch_21dB_DACatten_Q1to6_t1shots_optional/2025-10-27_22-04-57/study_data"
        #f"/data/QICK_data/run8/6transmon/round_robin/ABpaperdata3rdbatch_21dB_DACatten_Q1to6_t1shots_optional/{date}/study_data"
    #outerFolder_save_plots = f"/data/QICK_data/run8/6transmon/replotted_RR_data/{date}/"
    outerFolder_save_plots = r"C:\Users\Arianna\Documents\Grad\Research\CosmicQ\QUIET\run8\ABpaperdata3rdbatch_21dB_DACatten_Q1to6_t1shots_optional/replotted_RR_data/2025-10-27_22-04-57/t1_ge/avg_IQ_method/"
        #f"/data/QICK_data/run8/6transmon/replotted_RR_data/{date}/avg_IQ_method/"
    saved_shots_t1 = True # for plot_t1. plot_t1_shots_analysis does both methods regardless of this flag (purpose if to compare them).
    per_pt_errs_T1 = True
    plotter = PlotAllRR(date, figure_quality, save_figs, fit_saved, signal, run_name, run_number, tot_num_of_qubits, outerFolder,
                      outerFolder_save_plots, unique_folder_path, saved_shots = saved_shots_t1, per_pt_errs = per_pt_errs_T1)
    plotter.run(plot_res_spec = False, plot_q_spec = False, plot_rabi = False, rabi_rolling_avg=False, plot_ss = False,
                plot_ss_hist_only=False,ss_plot_title = None, ss_plot_gef = False, plot_t1 = False,
                plot_t2r = False, plot_t2e = False, plot_rabis_Qtemps = False, plot_t1_shots_analysis = True)

################################################# T1 vs Time Plots #################################################
if t1_analysis_flags["t1_vs_time_plots"]:
    t1_vs_time.plot_with_errs(date_times_t1, t1_vals, t1_fit_err, show_legends)

############################################### T1 hist/cumul/err Plots #############################################
if t1_analysis_flags["t1_hists"]:
    t1_distribution_plots = T1HistCumulErrPlots(figure_quality, final_figure_quality, tot_num_of_qubits, top_folder_dates,
                                                save_figs, fit_saved, signal, data_path, plots_path, run_name, run_notes, run_number, fridge=FRIDGE)
    dates, t1_vals, t1_errs = t1_distribution_plots.run(exp_extension="_ge", saved_shots = process_shots_t1ge)
    t1_std_values, t1_mean_values = t1_distribution_plots.plot(dates, t1_vals, t1_errs, show_legends)

###############################################  QICKLab shot-based T1 (with thresholding option) ############################
if t1_analysis_flags["Qicklab_T1_processing_allQs"]:
    study_dir = r"C:\Users\Arianna\Documents\Grad\Research\CosmicQ\QUIET\run8" # on Arianna's local pc
        #"/data/QICK_data/run8/6transmon/round_robin" # on qubituser-daq01
    substudy = 'ABpaperdata3rdbatch_21dB_DACatten_Q1to6_t1shots_optional'
        #'AB_paper_datadump_T1_Analysis' # on qubituser-daq01
    data_dir = os.path.join(study_dir, substudy)
    dataset = '2025-10-27_22-04-57'
    res_phase = [0, 0, 0, 0, 0, 0]  # can be pulled from system config of optimization rspec or qspec (any measurement before SSF overwrites it)
    ro_length = [249, 345, 230, 326, 307, 384] # from QICK us2cycles conversion. QICK calculates it as: ro_length_cycles = trunc(res_length_us * decimated_MHz)
    iminuit_method_t1fit = True # Instead of the default Curvefit() T1 fitting, do you want to use iminuit?
    ssf_numbins = 55
    method_ssf = "max_contrast" # "gauss2" and "max_contrast" are the two options. This defines how the thresh and fid are calc in ssf
    do_thresholding = True # thresholding for T1 analysis?
    verbose = False 
    plot_threshold = False 
    plot_t1_round = True
    save_rejected_plots = False
    max_t1_keep = 100
    rounds = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18]

    save_good_t1plts_dir = plots_path
    
    qicklab_out = run_qicklab_t1_all_qubits(
        data_dir=data_dir,
        dataset=dataset,
        qubits_to_analyze=num_of_qubits,                 # or however many are in the H5 files
        res_phase=res_phase,                # list, length = n_qubits
        ro_length=ro_length,                # list, length = n_qubits
        method_ssf=method_ssf,              # e.g. "max_contrast" or "gauss2"
        ssf_numbins=ssf_numbins,
        do_thresholding=do_thresholding,   
        iminuit_method_t1fit=iminuit_method_t1fit,
        selected_rounds=rounds,
        per_pt_errs = per_pt_errs_t1,
        plot_threshold=plot_threshold,               # or True if you want SSF/auto-thresh plots
        save_plot_t1_round=plot_t1_round,     # save plots for ACCEPTED rounds (no show)
        save_rejected_plots=save_rejected_plots,  # save plots for REJECTED rounds above max_t1_keep
        save_plt_dir = save_good_t1plts_dir,
        rejected_plots_dir=plots_path,
        max_t1_keep=max_t1_keep,
        verbose=verbose,
    )
################################## Comparing Offline T1 shots vs Qicklab Processed Shots with Thresholding #############
if t1_analysis_flags["t1_qicklab_vs_offline_shots"]:
    comp = comp_t1_methods_allQs_offline_vs_qicklab(
        qicklab_out=qicklab_out,  # from the QICKLab runner (shots+thresholding)
        offline_tuple=offline_tuple,  # from the offline processing run()
        out_dir=r"C:\Users\Arianna\Documents\Grad\Research\CosmicQ\QUIET\run8\ABpaperdata3rdbatch_21dB_DACatten_Q1to6_t1shots_optional\t1_ge_analysis",
        save_comp_results_plot=save_figs,
        max_t1 = max_t1_keep
    )

################################## Comparing Offline Averaged IQ Shots vs QICK Averaged IQ ##################################
if t1_analysis_flags["t1_offline_shots_vs_QICK_Avg"]:
    comp_offline_vs_qick = run_t1_comparison_offline_vs_qick_avg(
        top_folder_dates=top_folder_dates, plots_path=plots_path,
        run_name=run_name, run_number=run_number, fridge=FRIDGE,
        num_of_qubits=num_of_qubits, figure_quality=figure_quality,
        final_figure_quality=final_figure_quality, fit_saved=fit_saved,
        signal=signal, per_pt_errs=False, show_legends=False,
        sharey=True, show_figs=True, save_figs=save_figs, max_t1=None
    )