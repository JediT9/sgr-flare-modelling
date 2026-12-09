# Imports
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from numpy import pi
import scipy
from scipy.integrate import solve_ivp
import time
import warnings
from line_profiler import profile
from numba import njit, float64, jit
warnings.filterwarnings("error")
warnings.filterwarnings("ignore", message="delta_grad == 0.0. Check if the approximated function is linear.")


# Define constants
sag_a_r_s = 1.2 * 10 ** 10  # https://academic.oup.com/mnras/article/421/2/1315/1134797?login=false
r_g = sag_a_r_s / 2
c = 2.99792458 * 10 ** 8  # https://physics.nist.gov/cgi-bin/cuu/Value?c 

def q_squared_to_b_squared(q, v):
    """Convert from periastron to impact parameter b.  UPDATED TO HAVE q IN UNITS OF R_G"""
    gamma = 1 / np.sqrt(1 - (v / c) ** 2)
    b_squared = q ** 2 * (c / v) ** 2 * (1 / (1 - 2 / q) - 1 / gamma ** 2)
    return b_squared


def process_radius_step_orbit_solve_ivp(r, t, gamma, h_on_c, lightspeed):
    """Calculate dt/dr at a given distance, where r and b are in terms of r_g.  UPDATED FOR NEW COORDINATES."""
    try:
        d_tau = -1 / (lightspeed * np.sqrt(gamma ** 2 - (1 - 2 / r) * (1 + (h_on_c / r) ** 2) + 5 * 10 ** -13))
        # d_tau = -1 / np.sqrt(energy_term - (1 - r_s / r) * (lightspeed ** 2 + h ** 2 / r ** 2) + 0.00001)
        d_t = -1 / (lightspeed * (1 - 2 / r) / gamma * np.sqrt(gamma ** 2 - (1 - 2 / r) * (1 + (h_on_c / r) ** 2) + 5 * 10 ** -13))
    except RuntimeWarning:
        print(r, gamma, h_on_c, lightspeed)
        print(f"dtau sqrt = {gamma ** 2} - {(1 - 2 / r) * (1 + (h_on_c / r) ** 2)}")
        print(f"dt sqrt = {gamma ** 2 - (1 - 2 / r) * (1 + (h_on_c / r) ** 2)}")
        raise RuntimeWarning
    return np.array([d_tau, d_t])


def calc_radius_loss(distance, fudge, dt):
    """UPDATED TO BE DISTANCE AS A MULTIPLE OF R_G"""
    dr_frag = fudge * 10 / (200) * (distance / 10) ** -3 * dt
    return dr_frag


# @jit(float64[:](float64[:], float64[:], float64, float64, float64, float64, float64))
@profile
@njit(cache=True)
def calc_flare_curve(ode_result_r, ode_result_tau, vaporization_fudge_factor, min_boulder_size, max_boulder_size, progenitor_radius, boulder_size_power_law):
    """calculate the flare shape from an orbit"""
    initial_radius = np.linspace(min_boulder_size, max_boulder_size, 1000)
    rho = 1000
    epsilon = 0.1
    dt = ode_result_tau[1:] - ode_result_tau[:-1]
    radius_loss_rate = vaporization_fudge_factor * 10 / 200 * (ode_result_r[1:] / 10) ** -3
    radius_loss_at_each_t = radius_loss_rate * dt
    total_radius_lost = np.cumsum(radius_loss_at_each_t)

    scale_factors = initial_radius ** -boulder_size_power_law
    total_volume = (4 / 3) * pi * progenitor_radius ** 3
    unscaled_fragment_volume = np.sum(scale_factors * (4 / 3) * pi * initial_radius ** 3)
    scale_factors_volume_adjusted = scale_factors * total_volume / unscaled_fragment_volume

    # add each fragment size's contribution at every time
    scaled_luminosities = np.zeros(len(total_radius_lost))
    for fragment in range(len(initial_radius)):
        for time_step in range(len(total_radius_lost)):
            radius_at_this_time = max(initial_radius[fragment] - total_radius_lost[time_step], 0.)
            scaled_luminosities[time_step] += scale_factors_volume_adjusted[fragment] * radius_at_this_time ** 2

    scaled_luminosities *= radius_loss_rate
    scaled_luminosities *= (1 - 2 / ode_result_r[1:])  # Added to account for redshift
    scaled_luminosities *= (epsilon * c ** 2 * 4 * pi * rho)

    # already sorted above now:
    # scaled_luminosities /= dt  # Added to give rate per unit time
    # cancelling dt also avoids 0/0 if two stored proper times are identical :)
    return scaled_luminosities


# Integrate over an orbit using solve_ivp and return its luminosity curve
@profile
def new_integrate_luminosity(time_points, v_inf, b_inf, progenitor_radius, vaporization_fudge_factor, boulder_size_power_law, perihelion_time, 
                             min_boulder_size, max_boulder_size, prints=False):
    # Other parameters
    if prints:
        print(v_inf)
    initial_distance = 30
    gamma =  1 / np.sqrt(1 - (v_inf / c) ** 2)
    angular_momentum_h = v_inf * b_inf * gamma / c

    solve_ivp_args = (gamma, angular_momentum_h, c)
    b_coeff = v_inf ** 2 * b_inf ** 2 / c ** 2
    gamma_term = 1 - (v_inf/c) ** 2
    root_q = np.roots(np.array([1 - gamma_term, 2 * gamma_term, -b_coeff, 2 * b_coeff]))
    if root_q.dtype == 'float64':
        numerical_q = np.max(root_q)
        defined_q = True
    else:
        numerical_q = 2.001
        defined_q = False       

    ode_result = solve_ivp(process_radius_step_orbit_solve_ivp, (initial_distance, numerical_q), np.array([0, 0]), 
                                           t_eval=np.logspace(np.log10(initial_distance - numerical_q - 0.000001), -10, time_points) + numerical_q, 
                                           args=solve_ivp_args, rtol=10 ** -10, atol=10**-12)

    ode_result.y = ode_result.y * r_g
    closest_approach = ode_result.y[:, -1]
    if defined_q:
        flipped_proper_times = np.flip(-ode_result.y[0, :-1] + 2 * ode_result.y[0, -1])
        flipped_observer_times = np.flip(-ode_result.y[1, :-1] + 2 * ode_result.y[1, -1])
        flipped_times = np.vstack((flipped_proper_times, flipped_observer_times))
        ode_result.y = np.hstack((ode_result.y, flipped_times))
        ode_result.t = np.append(ode_result.t, np.flip(ode_result.t[:-1]))

    scaled_luminosities = calc_flare_curve(ode_result.t, ode_result.y[0, :], vaporization_fudge_factor,
                                           min_boulder_size, max_boulder_size,
                                           progenitor_radius, boulder_size_power_law)

    if prints:
        print("int finished")
        print(ode_result.message)
        plt.figure()
        plt.plot(ode_result.y[0, :], ode_result.t)
        plt.plot(ode_result.y[1, :], ode_result.t)
        plt.show()

    if prints:
        plt.figure()
        plt.plot(ode_result.y[1, 1:], scaled_luminosities)
        # plt.plot(ode_result.y[1, 1:], total_radius_lost / np.max(total_radius_lost))
        # plt.plot(ode_result.y[1, 1:], np.diff(ode_result.y[0, :]))
        plt.xlabel("Time [s]")
        plt.ylabel("Predicted luminosity")
        plt.show()
    return ode_result, scaled_luminosities, closest_approach


@profile
def old_integrate_luminosity(time_points, v_inf, b_inf, progenitor_radius, vaporization_fudge_factor, boulder_size_power_law, perihelion_time,
                             min_boulder_size, max_boulder_size, prints=False):
    # Other parameters
    if prints:
        print(v_inf)
    initial_distance = 30
    initial_radius = np.linspace(min_boulder_size, max_boulder_size, 1000)
    rho = 1000
    epsilon = 0.1
    gamma =  1 / np.sqrt(1 - (v_inf / c) ** 2)
    angular_momentum_h = v_inf * b_inf * gamma / c

    solve_ivp_args = (gamma, angular_momentum_h, c)
    b_coeff = v_inf ** 2 * b_inf ** 2 / c ** 2
    gamma_term = 1 - (v_inf/c) ** 2
    root_q = np.roots(np.array([1 - gamma_term, 2 * gamma_term, -b_coeff, 2 * b_coeff]))
    if root_q.dtype == 'float64':
        numerical_q = np.max(root_q)
        defined_q = True
    else:
        numerical_q = 2.001
        defined_q = False

    ode_result = solve_ivp(process_radius_step_orbit_solve_ivp, (initial_distance, numerical_q), np.array([0, 0]),
                                           t_eval=np.logspace(np.log10(initial_distance - numerical_q - 0.000001), -10, time_points) + numerical_q,
                                           args=solve_ivp_args, rtol=10 ** -10, atol=10**-12)

    ode_result.y = ode_result.y * r_g
    closest_approach = ode_result.y[:, -1]
    if defined_q:
        flipped_proper_times = np.flip(-ode_result.y[0, :-1] + 2 * ode_result.y[0, -1])
        flipped_observer_times = np.flip(-ode_result.y[1, :-1] + 2 * ode_result.y[1, -1])
        flipped_times = np.vstack((flipped_proper_times, flipped_observer_times))
        ode_result.y = np.hstack((ode_result.y, flipped_times))
        ode_result.t = np.append(ode_result.t, np.flip(ode_result.t[:-1]))

    if prints:
        print("int finished")
        print(ode_result.message)
        plt.figure()
        plt.plot(ode_result.y[0, :], ode_result.t)
        plt.plot(ode_result.y[1, :], ode_result.t)
        plt.show()
    radius_loss_at_each_t = calc_radius_loss(ode_result.t[1:], vaporization_fudge_factor, np.diff(ode_result.y[0, :]))
    total_radius_lost = np.empty_like(radius_loss_at_each_t)
    np.cumsum(radius_loss_at_each_t, out=total_radius_lost)
    if prints:
        print(np.max(total_radius_lost))
    radiuses_at_each_time = np.tile(total_radius_lost, (len(initial_radius), 1))
    radiuses_at_each_time = np.transpose(radiuses_at_each_time)
    np.subtract(initial_radius, radiuses_at_each_time, out=radiuses_at_each_time)
    radiuses_at_each_time[radiuses_at_each_time < 0] = 0
    calculate_luminosities = np.transpose(np.tile(radius_loss_at_each_t, (len(initial_radius), 1)))
    np.square(radiuses_at_each_time, out=radiuses_at_each_time)
    np.multiply(calculate_luminosities, radiuses_at_each_time, out=calculate_luminosities)
    calculate_luminosities *= (1 - 2 / (ode_result.t[1:]))[:, None] # Added to account for redshift
    scale_factors = initial_radius ** -boulder_size_power_law
    total_volume = (4/3) * pi * progenitor_radius ** 3
    unscaled_fragment_volume = np.sum(scale_factors * (4/3) * pi * initial_radius ** 3)
    scale_factors_volume_adjusted = scale_factors * total_volume / unscaled_fragment_volume
    scaled_luminosities = np.empty_like(radius_loss_at_each_t)
    np.dot(calculate_luminosities, scale_factors_volume_adjusted, out=scaled_luminosities)
    scaled_luminosities *= (epsilon * c ** 2 * 4 * pi * rho)
    scaled_luminosities /= np.diff(ode_result.y[0, :])  # Added to give rate per unit time

    if prints:
        plt.figure()
        plt.plot(ode_result.y[1, 1:], scaled_luminosities)
        # plt.plot(ode_result.y[1, 1:], total_radius_lost / np.max(total_radius_lost))
        # plt.plot(ode_result.y[1, 1:], np.diff(ode_result.y[0, :]))
        plt.xlabel("Time [s]")
        plt.ylabel("Predicted luminosity")
        plt.show()
    return ode_result, scaled_luminosities, closest_approach



def calc_error_in_flare_shape(inputs, flare_info, time_res, plot=False):
    """Calculate the error in flare shape for a given set of flare parameters"""

    # Define a constant to convert from JWST mJy to Watts
    fraction_of_luminosity_in_2_micron = 10 ** -28

    v_unitless, b_of_r_g, r_i, vap_fudge, boulder_size_power_law, perihelion_time, min_boulder_size, max_boulder_size, platform = inputs
    b_inf = b_of_r_g
    v = v_unitless
    integrated_orbit, flare_brightness, closest_approach_times = new_integrate_luminosity(time_res, v, b_inf, r_i, vap_fudge, boulder_size_power_law, perihelion_time, min_boulder_size, max_boulder_size, plot)
    scaled_brightness = flare_brightness * fraction_of_luminosity_in_2_micron

    # Do linear interpolation to find the brightness at observation times
    obs_times = flare_info[:, 0]
    times = closest_approach_times[1] + (obs_times - perihelion_time)  # Times in reference to t=0 at R=30r_g, which is used by the orbit integrator
    predicted_brightness = np.interp(times, integrated_orbit.y[1, 1:], scaled_brightness)

    if plot:
            plt.figure()
            plt.plot(times, flare_info[:, 1] - platform, label="Observed")
            plt.plot(times, predicted_brightness, label="Predicted")
            plt.legend()
            plt.xlabel("Time")
            plt.ylabel("Luminosity [mJy]")
            plt.show()

    error = flare_info[:, 1] - platform - predicted_brightness
    return np.sum(error ** 2)


def valid_flare_constraint(input_params):
    """Calculate the difference between the current b and the max allowed b for that velocity"""
    max_b = q_squared_to_b_squared(30, input_params[0])
    return max_b - input_params[1] ** 2


def main():
    # Load in section of observed light curve
    all_results = np.zeros((1, 9))
    flares_to_test = np.array([[60390.282, 250],
                               [60407.2443, 300],
                               [60407.3405, 250], 
                               [60407.33275, 400],
                               [60407.39708, 1600],
                               [60405.34747, 600]])
    jwst_data = np.loadtxt('sgr-flare-modelling/sgra_lw_frame_lightcurve_all.csv', delimiter=',', skiprows=1, usecols=(4, 6, 7))
    for flare in flares_to_test:
        section_around_flare = jwst_data[abs(jwst_data[:, 0] - flare[0]) * 24 * 3600 < flare[1]]
        section_around_flare[:, 0] = (section_around_flare[:, 0] - flare[0]) * 24 * 3600

        con = scipy.optimize.NonlinearConstraint(valid_flare_constraint, 0, np.inf)
        result = scipy.optimize.differential_evolution(calc_error_in_flare_shape, ((1, 10 ** 6), (1, 100000), (1, 100000), (0.001, 10), (1.4, 2), (-1000, 1000), (1, 1.1), (200, 201), (-10, 10)), args=(section_around_flare, 8000),
                                                       workers=20, updating='deferred', constraints=con)
        print(result.x, calc_error_in_flare_shape(result.x, section_around_flare, 8000))
        print(result.nfev, result.nit)
        all_results = np.vstack((all_results, result.x))

    np.savetxt('sgr-flare-modelling/results_improved_v_range.csv', all_results, delimiter=',')
    calc_error_in_flare_shape(result.x, section_around_flare, 8000, True)


def testing_runtimes():
    """Benchmark how long a function is taking to run"""
    print(time.perf_counter())
    new_integrate_luminosity(8000, 100000, 12000, 5000, 1, 1.8, 0, 1, 200)
    repeats = 10
    start2 = time.perf_counter()
    for _ in range(repeats):
        orbit, flare, closest = new_integrate_luminosity(8000, 100000, 12000, 5000, 1, 1.8, 0, 1, 200)
    stop2 = time.perf_counter()
    start1 = time.perf_counter()
    for _ in range(repeats):
        orbit, flare, closest = old_integrate_luminosity(8000, 100000, 12000, 5000, 1, 1.8, 0, 1, 200)
    stop1 = time.perf_counter()
    print(f'New version took {(stop2 - start2):.2f}s, {(stop2 - start2) / repeats}s per iteration')
    print(f'Old version took {(stop1 - start1):.2f}s, {(stop1 - start1) / repeats}s per iteration')

if __name__ == '__main__':
    testing_runtimes()