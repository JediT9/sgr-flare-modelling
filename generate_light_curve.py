# Imports
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import scipy
from datetime import date
import time
import warnings
import multiprocessing
from Fitting_flare import *
from line_profiler import profile
from tqdm import tqdm
warnings.filterwarnings("error")
warnings.filterwarnings("ignore", category=DeprecationWarning)


def f_v_inf(v_inf):
    """Return the probability of a given velocity occurring"""
    dispersion = 10 ** 5
    term_1 = np.sqrt(2 / np.pi) * v_inf ** 2 / dispersion ** 3
    term_2 = np.exp(-0.5 * v_inf ** 2 / dispersion ** 2)
    return term_1 * term_2

def generate_random_parameters(num_flares: int, length):
    """Generate parameters defining a set of flares to be integrated when generating the full lightcurve.
    num_flares is number of flares to generate paramteres for, length is the length of time over which perihelions are spread
    """

    # Define fixed parameters
    vap_fudge, boulder_law, min_boulder, max_boulder, platform = 1, 1.6, 1, 200, 0

    # Parameters to vary
    v_min, v_max = 1, 10 ** 6
    f_vs = f_v_inf(np.linspace(v_min, v_max, 1000000))
    v_cum_dist = np.cumsum(f_vs)
    untransformed_vs = np.random.rand(num_flares)
    vs = np.interp(untransformed_vs, v_cum_dist, np.linspace(v_min, v_max, 1000000))

    b_min, b_max = 1, 10 ** 5
    f_bs = np.linspace(b_min, b_max, 100000) / np.sum(np.linspace(b_min, b_max, 100000))
    b_cum_dist = np.cumsum(f_bs)
    untransformed_bs = np.random.rand(num_flares)
    bs = np.interp(untransformed_bs, b_cum_dist, np.linspace(b_min, b_max, 100000))

    r_min, r_max = 200, 1000000
    f_rs = np.linspace(r_min, r_max, 100000) ** -3 / np.sum(np.linspace(r_min, r_max, 100000) ** -3)
    r_cum_dist = np.cumsum(f_rs)
    untransformed_rs = np.random.rand(num_flares)
    rs = np.interp(untransformed_rs, r_cum_dist, np.linspace(r_min, r_max, 100000))

    tidally_disrupt_times = np.random.uniform(0, length, num_flares)

    # Combine into single array and screen out ones with q > 30
    flare_params = np.vstack((vs, bs, rs, np.full(num_flares, vap_fudge), np.full(num_flares, boulder_law), tidally_disrupt_times, 
                              np.full(num_flares, min_boulder), np.full(num_flares, max_boulder), np.full(num_flares, platform)))
    flare_params = np.transpose(flare_params)[flare_params[1, :] ** 2 < q_squared_to_b_squared(29.5, flare_params[0, :])]

    return flare_params


@profile
def process_orbit_integration(params, args):
    """Take in a given set of params, and organise the output"""
    times = args
    orbit, flare, closest_approaches = new_integrate_luminosity(8000, *params)
    flare_to_use = np.interp(times, orbit.y[1, 1:] + params[5], flare, left=0, right=0)
    return flare_to_use


def unpacking_apply_along_axis(all_args):
    """Accounts for pool.map only supplying a single argument"""
    start = time.perf_counter()
    (sub_arr, times) = all_args
    lc = np.zeros_like(times)
    num_rows = sub_arr.shape[0]
    peaks = np.empty((num_rows, 2))
    for row_index in tqdm(range(num_rows)):
        params = sub_arr[row_index, :]
        orbit, flare, closest_approaches = new_integrate_luminosity(8000, *params)
        flare_to_use = np.interp(times, orbit.y[1, 1:] + params[5], flare, left=0, right=0)
        lc += flare_to_use
        peaks[row_index, -2] = np.max(flare_to_use)
        peaks[row_index, -1] = np.sum(flare_to_use / np.append(np.mean(np.diff(times)), np.diff(times)))
    
        
    print(f"total time: {time.perf_counter() - start}")
    return [lc, np.hstack((sub_arr, peaks))]



def parallel_apply_along_axis(arr, args):
    """Allow numpy's apply along axis to be parallelised by splitting the array, based on Eric Lebigot's answer on 
    https://stackoverflow.com/questions/45526700/easy-parallelization-of-numpy-apply-along-axis"""
    chunks = [tuple([sub_arr, args]) for sub_arr in np.array_split(arr, 50)]
    pool = multiprocessing.Pool()
    individual_results = pool.map(unpacking_apply_along_axis, chunks)
    pool.close()
    pool.join()
    return np.sum(np.array([row[0] for row in individual_results]), 0), np.vstack([row[1] for row in individual_results])


def generate_lightcurve(num_flares, length, num_time_points):
    """Generate an expected sgr A* light curve with the given number of flares spread across a given length of time"""
    flare_params = generate_random_parameters(int(num_flares / 0.04), length)  # num_flares is scaled up as only ~5% of generated will pass checks
    all_times = np.linspace(0, length, num_time_points)
    flare_params = flare_params[:num_flares, :]
    total_flux, flare_params = parallel_apply_along_axis(flare_params, args=(all_times))
    return np.vstack((all_times, total_flux)), flare_params


def main():
    save_file = '/home/users/tke61/sgr-flare-modelling/Generated_lc/generated_run_10fps'
    num_flares, length, dt = 1000000, 100000, 2
    while True:
        lightcurve, parameters = generate_lightcurve(num_flares, length, int(length / dt))
        lightcurve = np.transpose(lightcurve)
        try:
            existing_lc = np.loadtxt(save_file + '_lc.txt')
            lightcurve[:, 0] += existing_lc[-1, 0] + (100 * dt)
            existing_params = np.loadtxt(save_file + '_params.txt')
            np.savetxt(save_file + '_lc.txt', np.vstack((existing_lc, lightcurve)))
            np.savetxt(save_file + '_params.txt', np.vstack((existing_params, parameters)))
        except FileNotFoundError:
            np.savetxt(save_file + '_lc.txt', lightcurve)
            np.savetxt(save_file + '_params.txt', parameters)
        # plt.figure()
        # plt.plot(lightcurve[:, 0], lightcurve[:, 1])
        # # plt.yscale('log')
        # plt.xlabel("Time [s]")
        # plt.ylabel('Total observed flux')
        # plt.title(f"Number of flares={num_flares}")

        # fig, axs = plt.subplots(4)
        # indices = [0, 1, 2, 5]
        # names = ["v", 'b', 'r_i', 'tidal disrupt time']
        # for index in range(len(indices)):
        #     axs[index].hist(parameters[:, indices[index]], 50, label=names[index])
        #     axs[index].legend()

        # plt.show()
        break


if __name__ == '__main__':
    main()
