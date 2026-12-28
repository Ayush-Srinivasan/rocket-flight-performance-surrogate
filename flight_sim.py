from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.constants import g, pi
from ambiance import Atmosphere
import matplotlib.pyplot as plt

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

@dataclass
class SimInputs:
    thrust: float                                # N
    dry_mass: float                              # kg
    Isp: float                                   # s
    burn_time: float                             # s
    rocket_diameter:float                        # m
    OF: float                                    # N/A
    initial_height: float                        # m
    initial_velocity: float                      # m/s
    step_time: float                             # s
    max_step: int                                # N/A
    rail_length: float                           # m
    drag_curve_file_path: str                    # N/A
    Cd_powered_off_scale: float                  # N/A

@dataclass
class SimOutputs:
    altitude: NDArray[np.float64]                # m
    velocity: NDArray[np.float64]                # m/s
    time: NDArray[np.float64]                    # s
    fuel_mass: float                             # kg
    oxidizer_mass: float                         # kg
    mass_flow: float                             # kg/s
    rail_velocity: float                         # m/s
    apogee: float                                # m
    max_velocity: float                          # m/s
    max_ascent_time: float                       # s
    impulse: float                               # N-s
    thrust_weight_ratio: float                   # N/A
    initial_mass: float                          # kg



# loading csv of drag curve 
def load_drag_curve(drag_curve_path):
    drag_curve = pd.read_csv(drag_curve_path) # reads csv file
    mach = np.array(drag_curve['M']) # mach number
    Cd = np.array(drag_curve['C_D']) # drag coefficient
    # error check to make sure cd vs mach curve match indicies
    if len(mach) != len(Cd):
        raise ValueError("Mach and Cd arrays do not have the same length")
    
    return mach, Cd


# drag interpolation for C_d
def drag_function(v, a, drag_curve_mach, drag_curve_CD):

    Mach = abs(v)/a # Mach equation

    Mach = min(max(Mach, drag_curve_mach[0]),drag_curve_mach[-1])

    Cd = np.interp(Mach, drag_curve_mach, drag_curve_CD)

    return Cd


# 1 degree of freedom rocket physics model
def one_dof_physics_model(inputs: SimInputs):

    # set up inputs from simulation
    thrust = inputs.thrust
    dry_mass = inputs.dry_mass
    Isp = inputs.Isp
    OF = inputs.OF
    burn_time = inputs.burn_time
    max_step = inputs.max_step
    initial_height = inputs.initial_height
    initial_velocity = inputs.initial_velocity
    step_time = inputs.step_time
    drag_curve = inputs.drag_curve_file_path
    Cd_powered_off_scale = inputs.Cd_powered_off_scale
    diameter = inputs.rocket_diameter
    rail_length = inputs.rail_length

    # set up constants from simulation
    earth_radii = 6378100 # m

    drag_curve_mach, drag_curve_Cd = load_drag_curve(drag_curve) # drag curve data

    # parameters calculation
    cross_sectional_area = pi * diameter**2 /4 # m^2
    
    # mass setup
    m_dot = thrust/ (Isp * g) # kg/s
    f_dot = m_dot * (1 / (1 + OF))
    ox_dot = m_dot * OF / (1 + OF)

    fuel_mass = f_dot * burn_time # kg
    oxidizer_mass = ox_dot * burn_time # kg
    initial_mass = dry_mass + fuel_mass + oxidizer_mass # kg
    
    m = np.zeros(max_step + 1)
    m[0] = initial_mass 
    
    # initalize time
    t = np.zeros(max_step + 1)

    # initialize height and velocity arrays
    h = np.zeros(max_step + 1)
    v = np.zeros(max_step + 1)
    h[0] = initial_height
    v[0] = initial_velocity

    # set default final index
    final_index = max_step

    # Update time
    for i in range(max_step):
        t[i+1] = t[i] + step_time
        
        # Calculate thrust and drag forces

        # Calculate thrust based on burn time
        if t[i] < burn_time:
            thrust_force = thrust # N
            current_m_dot = m_dot # kg/s
        else:
            thrust_force = 0 # Thrust ceases after burn time
            current_m_dot = 0 # kg/s
    
        if max(h[i],0) <= 80E3: # 80000 m altitude limit
            atm = Atmosphere(h[i], 0)
            
            a = atm.speed_of_sound[0]
            air_density = atm.density[0]


            C_d = drag_function(v[i], a, drag_curve_mach, drag_curve_Cd) # estimates drag as a function of velocity and (Mach)
            
            if t[i] >= burn_time:
                C_d = C_d * Cd_powered_off_scale # ranges from 1-1.4 times the coast scale

            drag_force = 0.5 * C_d * v[i]*abs(v[i]) * cross_sectional_area * air_density

        else:
            drag_force = 0

        # gravity
        g_step = g * (earth_radii/ (earth_radii + h[i]))**2

        # Calculate net force and acceleration
        net_force = thrust_force - drag_force - (m[i] * g_step)
        
        acceleration = net_force / m[i]
        
        # Update velocity and height
        v[i+1] = v[i] + acceleration * step_time
        
        h[i+1] = h[i] + v[i] * step_time
        
        m[i+1] = m[i] - current_m_dot * step_time

        # Check if vehicle has gone to less than 0 m/s
        if i > 1 and h[i+1] < h[i]:
            final_index = i
            break

    # trim variables to max array size
    altitude = h[:final_index + 1]     # m
    velocity = v[:final_index + 1]     # m/s
    time = t[:final_index + 1]  # s

    # flight performance parameters
    apogee = max(altitude)
    max_velocity = max(velocity)
    max_ascent_time = time[np.argmax(altitude)]
    impulse = thrust * burn_time 
    thrust_weight_ratio = thrust / (initial_mass * g)

    # find rail velocity of system, rail velocity is velocity right at the end of the rail
    rail_velocity = np.mean(velocity[np.abs(altitude - rail_length) < 2]) # m/s

    outputs = SimOutputs(
        altitude=altitude,
        velocity=velocity,
        time=time,
        fuel_mass=fuel_mass,
        oxidizer_mass=oxidizer_mass,
        mass_flow=m_dot,
        rail_velocity=rail_velocity,
        apogee=apogee,
        max_velocity=max_velocity,
        max_ascent_time=max_ascent_time,
        impulse=impulse,
        thrust_weight_ratio=thrust_weight_ratio,
        initial_mass=initial_mass
    )

    return outputs

def GPR_model(X_train, y_train, X_test, y_test, kernel, plots_on=True):

    # scale training inputs
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # initalize model
    gpr = GaussianProcessRegressor(kernel=kernel, alpha=1e-8, n_restarts_optimizer=10, normalize_y=True, random_state=50)
    gpr.fit(X_train_scaled, y_train)

    # test model with test data
    test_data_scaled = scaler.transform(X_test)
    mean, std = gpr.predict(test_data_scaled, return_std=True)
    rmse = np.sqrt(mean_squared_error(y_test, mean))
    mae = mean_absolute_error(y_test, mean)
    r2 = r2_score(y_test, mean)
    residual = np.asarray(y_test) - mean

    if plots_on:
        fig, ax = plt.subplots(2, 1, figsize=(7, 7))
        fig.patch.set_facecolor("#191825")

        for a in ax:
            a.set_facecolor("#191825")
            
        ax[0].scatter(y_test, mean, color="#56B4E9", alpha=0.8)

        lower = min(y_test.min(), mean.min())
        upper = max(y_test.max(), mean.max())

        ax[0].plot(
            [lower, upper],
            [lower, upper],
            color="white",
            linestyle="--",
            linewidth=1.5
        )

        ax[0].set_xlabel("Simulated Apogee (km)")
        ax[0].set_ylabel("Predicted Apogee (km)")
        ax[0].set_title("GPR Predicted vs. Simulated Apogee")
        ax[0].grid(True)

        ax[1].scatter(y_test, residual, color="#009E73", alpha=0.8)
        ax[1].axhline(y=0, color="white", linewidth=3)
        ax[1].set_xlabel("Simulated Apogee (km)")
        ax[1].set_ylabel("Residual (km)")
        ax[1].set_title("Simulation - Prediction Residual (km)")
        ax[1].grid(True)

        fig.tight_layout()
        plt.show()

    return gpr, scaler, mean, std, rmse, mae, r2