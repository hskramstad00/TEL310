import math
import numpy as np
import matplotlib.pyplot as plt
import random
from scipy.stats import norm

def prob_normal_distrubution(a,b2):
    return (1/math.sqrt(2*math.pi*b2)) * math.exp(-1/2 *((a**2)/b2))

def prob_triangular_distrubution(a, b2):
    if abs(a) > math.sqrt(6*b2):
        return 0
    else:
        return (1/math.sqrt(6*b2)) - (abs(a)/(6*b2))
    
def sample_normal_distribution(b2):
    b = math.sqrt(b2)
    s = sum(random.uniform(-b,b) for i in range(12))
    return 0.5 * s
    
def sample_triangular_distribution(b2):
    b = math.sqrt(b2)
    s1 = random.uniform(-b,b)
    s2 = random.uniform(-b,b)
    return math.sqrt(6)/2 * (s1 + s2)


def motion_model_velocity(x_t,u_t,x_t_1, dt, noise_parameters):
    # Get variabels

    # modified to prevent division by zero

    # alpha 1-6 are robot-specific motion error parameters # noise

    # final pose (x',y',theta')
    x_final, y_final, theta_final = x_t

    # initial pose (x,y,theta)
    x, y, theta = x_t_1

    # control
    v, omega = u_t

    # calculate step 2 in labwork (coefficient)
    numerator = (x - x_final) * math.cos(theta) + (y - y_final) * math.sin(theta)
    denominator = (y - y_final) * math.cos(theta) - (x - x_final) * math.sin(theta)

    # added to prevent divison by zero
    eps = 1e-9
    if abs(denominator) < eps:
        denominator = eps if denominator >= 0 else -eps

    mu = 0.5 * (numerator/denominator)

    # step 3 and 4 center of rotation
    x_starr = (x + x_final)/2 + (mu * (y - y_final))
    y_starr = (y + y_final)/2 + (mu * (x_final - x))

    # step 5 radius
    r_starr = math.sqrt((x - x_starr)**2 + (y - y_starr)**2)

    # step 6
    delta_theta = math.atan2(y_final - y_starr, x_final - x_starr) - math.atan2(y - y_starr, x - x_starr)

    # step 7-9 velocities obtained from the hypotheses
    omega_hat = delta_theta/dt
    v_hat = omega_hat * r_starr
    gamma_hat = (theta_final - theta)/dt - omega_hat

    # step 10-12 calculate p1, p2 and p3
    p1 = prob_normal_distrubution(v - v_hat, noise_parameters['alpha1'] * v**2 + noise_parameters['alpha2'] * omega**2)
    p2 = prob_normal_distrubution(omega - omega_hat, noise_parameters['alpha3'] * v**2 + noise_parameters['alpha4'] * omega**2)
    p3 = prob_normal_distrubution(gamma_hat, noise_parameters['alpha5'] * v**2 + noise_parameters['alpha6'] * omega**2)

    return p1 * p2 * p3

def sample_motion_velocity(u_t, x_t_1, noise_parameters, dt, distribution='normal'):
    # variabels first

    # contorller, linear and angular velocity
    v, omega = u_t

    #inital pose (x,y,theta)
    x, y, theta = x_t_1

    # Add option choose which distribution to visulaize in plotting

    # no noise
    if distribution == 'none':
        v_hat = v
        omega_hat = omega
        gamma_hat = 0
    
    # Normal distribution
    elif distribution == 'normal':
        # callculating. step 2-4
        v_hat = v + sample_normal_distribution(noise_parameters['alpha1'] * v**2 + noise_parameters['alpha2'] * omega**2)
        omega_hat = omega + sample_normal_distribution(noise_parameters['alpha3'] * v**2 + noise_parameters['alpha4'] * omega**2)
        gamma_hat = sample_normal_distribution(noise_parameters['alpha5'] * v**2 + noise_parameters['alpha6'] * omega**2)
    
    # Triangular distribution
    elif distribution =='triangular':
        # callculating. step 2-4
        v_hat = v + sample_triangular_distribution(noise_parameters['alpha1'] * v**2 + noise_parameters['alpha2'] * omega**2)
        omega_hat = omega + sample_triangular_distribution(noise_parameters['alpha3'] * v**2 + noise_parameters['alpha4'] * omega**2)
        gamma_hat = sample_triangular_distribution(noise_parameters['alpha5'] * v**2 + noise_parameters['alpha6'] * omega**2)

    # Raise error if no distribution choosen
    else:
        raise ValueError("Distribution must be 'normal', 'triangular' or 'none'")

    # step 5. Radius
    r_hat = v_hat/omega_hat

    # step 6
    theta_hat = theta + omega_hat*dt

    # step 7
    x_final = x - r_hat * (math.sin(theta) - math.sin(theta_hat))
    y_final = y + r_hat * (math.cos(theta) - math.cos(theta_hat))
    theta_final = theta_hat + gamma_hat*dt

    return np.array([x_final, y_final, theta_final])

def motion_model_odometry(x_t, u_t, x_t_1, noise_parameters):
    # define variabels
    
    # u_t =(x_bar_t_1, x_bar_t)
    x_bar_t_1, x_bar_t = u_t

    # x_bar_t_.1 =(x_bar, y_bar_ theta_bar)
    x_bar, y_bar, theta_bar = x_bar_t_1

    # x_bar_t =(x_bar', y_bar', theta_bar')
    x_bar_final, y_bar_final, theta_bar_final = x_bar_t

    # x_t_1 =(x,y,theta)
    x, y, theta = x_t_1

    # x_t = (x', y', theta')
    x_final, y_final, theta_final = x_t

    # calculating. Step2
    delta_rot_1 = math.atan2(y_bar_final - y_bar, x_bar_final - x_bar) - theta_bar

    # step 3
    delta_trans = math.sqrt((x_bar_final - x_bar)**2 + (y_bar_final -y_bar)**2)

    # step 4
    delta_rot_2 = theta_bar_final - theta_bar - delta_rot_1

    # step 5
    delta_rot_1_hat = math.atan2(y_final - y, x_final - x) - theta

    # step 6
    delta_trans_hat = math.sqrt((x_final - x)**2 + (y_final - y)**2)

    # step 7
    delta_rot_2_hat = theta_final - theta - delta_rot_1_hat

    # step 8-10
    p1 = prob_normal_distrubution(delta_rot_1 - delta_rot_1_hat, noise_parameters['alpha1'] * abs(delta_rot_1) + noise_parameters['alpha2'] * delta_trans)
    p2 = prob_normal_distrubution(delta_trans - delta_trans_hat, noise_parameters['alpha3'] * abs(delta_rot_1) + noise_parameters['alpha4'] *(abs(delta_rot_1) + abs(delta_rot_2)))
    p3 = prob_normal_distrubution(delta_rot_2 - delta_rot_2_hat, noise_parameters['alpha5']* abs(delta_rot_2) + noise_parameters['alpha6'] * delta_trans)

    return p1 * p2 * p3



def sample_motion_model_odometry(u_t, x_t_1, noise_parameters, distribution = 'none'):
    # Define variabeles
    
    # x_t_1 = (x, y, theta)
    x, y, theta = x_t_1

    # u_t = (x_bar_t_1, x_bar_t)
    x_bar_t_1, x_bar_t = u_t

    # x_bar_t_1 = (x_bar, y_bar, theta_bar)
    x_bar, y_bar, theta_bar = x_bar_t_1

    # x_bar_t = (x_bar', y_bar', theta_bar')
    x_bar_final, y_bar_final, theta_bar_final = x_bar_t

    # calculating. step 2
    delta_rot_1 = math.atan2(y_bar_final - y_bar, x_bar_final - x_bar) - theta_bar

    # step 3
    delta_trans = math.sqrt((x_bar - x_bar_final)**2 + (y_bar - y_bar_final)**2)

    # step 4
    delta_rot_2 = theta_bar_final - theta_bar - delta_rot_1

    # Add option to choose which distribution to visulaize

    # No noise
    if distribution == 'none':
        delta_rot_1_hat = delta_rot_1
        delta_trans_hat = delta_trans
        delta_rot_2_hat = delta_rot_2
    
    # Normal distribution
    elif distribution == 'normal':

        # step 5
        delta_rot_1_hat = delta_rot_1 - sample_normal_distribution(noise_parameters['alpha1'] * (delta_rot_1**2) + noise_parameters['alpha2'] * (delta_trans)**2)

        # step 6
        delta_trans_hat = delta_trans - sample_normal_distribution(noise_parameters['alpha3'] * (delta_trans**2) + noise_parameters['alpha4'] * ((delta_rot_1**2) + (delta_rot_2**2)))

        # step 7
        delta_rot_2_hat = delta_rot_2 - sample_normal_distribution(noise_parameters['alpha5'] * (delta_rot_2**2) + noise_parameters['alpha6'] * (delta_trans**2))

    # Triangular distribution
    elif distribution == 'triangular':
        # step 5
        delta_rot_1_hat = delta_rot_1 - sample_triangular_distribution(noise_parameters['alpha1'] * (delta_rot_1**2) + noise_parameters['alpha2'] * (delta_trans)**2)

        # step 6
        delta_trans_hat = delta_trans - sample_triangular_distribution(noise_parameters['alpha3'] * (delta_trans**2) + noise_parameters['alpha4'] * ((delta_rot_1**2) + (delta_rot_2**2)))

        # step 7
        delta_rot_2_hat = delta_rot_2 - sample_triangular_distribution(noise_parameters['alpha5'] * (delta_rot_2**2) + noise_parameters['alpha6'] * (delta_trans**2))

    # Raise error if no distribution is choosen
    else:
        raise ValueError("Distribution must be 'normal', 'triangular' or 'none'")

    # step 8
    x_final = x + delta_trans_hat * math.cos(theta + delta_rot_1_hat)

    # step 9
    y_final = y + delta_trans_hat * math.sin(theta + delta_rot_1_hat)

    # step 10
    theta_final = theta + delta_rot_1_hat + delta_rot_2_hat

    # step 11   
    return [x_final, y_final, theta_final]