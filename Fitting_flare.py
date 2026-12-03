# Imports
import astropy.units as u
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import scipy
from datetime import date
import time
import warnings
warnings.filterwarnings("error")
warnings.filterwarnings("ignore", message="delta_grad == 0.0. Check if the approximated function is linear.")

matplotlib.use("tkagg")

# Define constants
sag_a_r_s = 1.2 * 10 ** 10 * u.m  # https://academic.oup.com/mnras/article/421/2/1315/1134797?login=false
r_g = sag_a_r_s / 2
c = 2.99792458 * 10 ** 8 * (u.m / u.s)  # https://physics.nist.gov/cgi-bin/cuu/Value?c 

def q_squared_to_b_squared(q, v):
    """Convert from periastron to impact parameter b.  UPDATED TO HAVE q IN UNITS OF R_G"""
    gamma = 1 / np.sqrt(1 - (v / c) ** 2)
    b_squared = q ** 2 * (c / v) ** 2 * (1 / (1 - 2 / q) - 1 / gamma ** 2)
    return b_squared

def process_time_step_orbit_solve_ivp(t, r_from_q, energy_term, h, q, lightspeed, r_s):
    """Calculate changes to r and the vaporization loss, modified for solve_ivp"""
    r = abs(r_from_q) + q
    dr = -1 * np.sqrt(energy_term - (1 - r_s / r) * (lightspeed ** 2 + h ** 2 / r ** 2))
    return dr


def process_radius_step_orbit_solve_ivp(r, t, gamma, h_on_c, lightspeed):
    """Calculate dt/dr at a given distance, where r and b are in terms of r_g.  UPDATED FOR NEW COORDINATES."""
    try:
        d_tau = -1 / (lightspeed * np.sqrt(gamma ** 2 - (1 - 2 / r) * (1 + (h_on_c / r) ** 2) + 10 ** -13))
        # d_tau = -1 / np.sqrt(energy_term - (1 - r_s / r) * (lightspeed ** 2 + h ** 2 / r ** 2) + 0.00001)
        d_t = -1 / (lightspeed * (1 - 2 / r) / gamma * np.sqrt(gamma ** 2 - (1 - 2 / r) * (1 + (h_on_c / r) ** 2) + 10 ** -13))
    except RuntimeWarning:
        print(r, gamma, h_on_c, lightspeed)
        print(f"dtau sqrt = {gamma ** 2} - {(1 - 2 / r) * (1 + (h_on_c / r) ** 2)}")
        print(f"dt sqrt = {gamma ** 2 - (1 - 2 / r) * (1 + (h_on_c / r) ** 2)}")
        raise RuntimeWarning
    return np.array([d_tau, d_t])


def calc_radius_loss(distance, fudge, dt):
    """UPDATED TO BE DISTANCE AS A MULTIPLE OF R_G"""
    dr_frag = fudge * 10 * u.m / (200 * u.s) * (distance / 10) ** -3 * dt
    return dr_frag


def check_if_correct_q(q, b, v):
    """UPDATED FOR NEW (r_g as unit length) COORDINATES"""
    total = (b ** 2 - q ** 2 * c ** 2 / v ** 2 * (1 / (1 - 2 / q) - (1 - (v / c) ** 2))).value
    return total

def numerically_determine_q(b, v):
    """Numerically determine the closest approach"""
    result = scipy.optimize.fsolve(check_if_correct_q, np.array([8]), args=(b, v))
    return result

# Integrate to find the time of periastron
def eqn_to_integrate_for_peri_time(r, energy_term, h, q, lightspeed, r_s):
    """Equation that gets integrated"""
    denom = np.sqrt(energy_term - (1 - r_s / r) * (lightspeed ** 2 + h ** 2 / r ** 2))
    return -1 / denom


def calc_peri_time(q, args):
    """Integrate with quadrature to analytically find the periastron time"""
    result = scipy.integrate.quad(eqn_to_integrate_for_peri_time, 60 * r_g.value, q.value, args=args)
    return result

# Integrate over an orbit using solve_ivp and return its luminosity curve
def new_integrate_luminosity(time_points, v_inf, b_inf, progenitor_radius, vaporization_fudge_factor, boulder_size_power_law, perihelion_time, 
                             min_boulder_size, max_boulder_size, prints=False):

    # Other parameters
    if prints:
        print(v_inf)
    try:
        v_inf.to(u.m / u.s)
    except AttributeError:
        v_inf = v_inf * u.m / u.s
    initial_distance = 30
    initial_radius = np.linspace(min_boulder_size, max_boulder_size, 1000) * u.m
    rho = 1000 * u.kg / (u.m ** 3)
    epsilon = 0.1
    gamma =  1 / np.sqrt(1 - (v_inf / c) ** 2)
    angular_momentum_h = v_inf * b_inf * gamma / c

    solve_ivp_args = (gamma.value, angular_momentum_h.value, c.value)
    try:
        numerical_q = numerically_determine_q(b_inf, v_inf)[0]
        defined_q = True
    except RuntimeWarning:
        numerical_q = 2.001
        defined_q = False
    start = time.perf_counter()

    ode_result = scipy.integrate.solve_ivp(process_radius_step_orbit_solve_ivp, (initial_distance, numerical_q), np.array([0, 0]), 
                                           t_eval=np.logspace(np.log10(initial_distance - numerical_q - 0.000001), -10, time_points) + numerical_q, 
                                           args=solve_ivp_args, rtol=10 ** -10, atol=10**-12)
    ode_result.y = ode_result.y * r_g.value
    closest_approach = ode_result.y[:, -1]
    if defined_q:
        flipped_proper_times = np.flip(-ode_result.y[0, :-1] + 2 * ode_result.y[0, -1])
        flipped_observer_times = np.flip(-ode_result.y[1, :-1] + 2 * ode_result.y[1, -1])
        flipped_times = np.vstack((flipped_proper_times, flipped_observer_times))
        ode_result.y = np.hstack((ode_result.y, flipped_times))
        ode_result.t = np.append(ode_result.t, np.flip(ode_result.t[:-1]))
    end = time.perf_counter()
    if prints:
        print(end - start)
        print("int finished")
        print(ode_result.message)
        plt.figure()
        plt.plot(ode_result.y[0, :], ode_result.t)
        plt.plot(ode_result.y[1, :], ode_result.t)
        plt.show()

    radius_loss_at_each_t = calc_radius_loss(ode_result.t[1:], vaporization_fudge_factor, np.diff(ode_result.y[0, :]) * u.s)
    total_radius_lost = np.cumulative_sum(radius_loss_at_each_t)
    if prints:
        print(np.max(total_radius_lost))
    radiuses_at_each_time = np.transpose(np.tile(total_radius_lost, (len(initial_radius), 1)))
    radius_at_t = np.add(-1 * radiuses_at_each_time, initial_radius)
    radius_at_t[radius_at_t < 0] = 0
    luminosities = (epsilon * c ** 2) * 4 * np.pi * rho * radius_at_t ** 2 * np.transpose(np.tile(radius_loss_at_each_t, (len(initial_radius), 1))) * \
                   (1 - 2 / (ode_result.t[1:][:, None])) # Added to account for redshift
    scale_factors = initial_radius ** -boulder_size_power_law
    total_volume = (4/3) * np.pi * progenitor_radius ** 3
    unscaled_fragment_volume = np.sum(scale_factors * (4/3) * np.pi * initial_radius ** 3)
    scale_factors_volume_adjusted = scale_factors * total_volume / unscaled_fragment_volume
    scaled_luminosities = np.sum(luminosities * scale_factors_volume_adjusted[None, :].value, axis=1)
    scaled_luminosities = scaled_luminosities / (np.diff(ode_result.y[0, :]) * u.s)  # Added to give rate per unit time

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
    v = v_unitless * u.m / u.s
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

    error = flare_info[:, 1] - platform - predicted_brightness.value
    return np.sum(error ** 2)


def valid_flare_constraint(input_params):
    """Calculate the difference between the current b and the max allowed b for that velocity"""
    max_b = q_squared_to_b_squared(30, input_params[0] * u.m / u.s)
    return max_b.value - input_params[1] ** 2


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


if __name__ == '__main__':
    main()