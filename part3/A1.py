import math
import numpy as np
import matplotlib.pyplot as plt
import random

def prob_normal_distrubution(a,b2):
    return (1/math.sqrt(2*math.pi*b2)) * (math.exp(-1/2 *a**2/b2))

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


def motion_model_velocity(x_t,u_t,x_t_1, dt, alpha):
    # Get variabels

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
    mu = 0.5 * (numerator/denominator)

    # step 3 and 4 center of rotation
    x_starr = (x + x_final)/2 + mu * (y - y_final)
    y_starr = (y + y_final)/2 + mu * (x_final - x)

    # step 5 radius
    r_starr = math.sqrt((x - x_starr)**2 + (y - y_starr)**2)

    # step 6
    delta_theta = math.atan2(y_final - y_starr, x_final - x_starr) - math.atan2(y - y_starr, x - x_starr)

    # step 7-9 velocities obtained from the hypotheses
    omega_hat = delta_theta/dt
    v_hat = omega_hat * r_starr
    gamma_hat = (theta_final - theta)/dt - omega_hat

    # step 10-12 calculate p1, p2 and p3
    p1 = prob_normal_distrubution(v - v_hat, alpha[0] * v**2 + alpha[1] * omega**2)
    p2 = prob_normal_distrubution(omega - omega_hat, alpha[2] * v**2 + alpha[3] * omega**2)
    p3 = prob_normal_distrubution(gamma_hat, alpha[4] * v**2 + alpha[5] * omega**2)

    return p1 * p2 * p3

def sample_motion_velocity(u_t, x_t_1, alpha, dt, distribution='normal'):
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
        v_hat = v + sample_normal_distribution(alpha[0] * v**2 + alpha[1] * omega**2)
        omega_hat = omega + sample_normal_distribution(alpha[2] * v**2 + alpha[3] * omega**2)
        gamma_hat = sample_normal_distribution(alpha[4] * v**2 + alpha[5] * omega**2)
    
    # Triangular distribution
    elif distribution =='triangular':
        # callculating. step 2-4
        v_hat = v + sample_triangular_distribution(alpha[0] * v**2 + alpha[1] * omega**2)
        omega_hat = omega + sample_triangular_distribution(alpha[2] * v**2 + alpha[3] * omega**2)
        gamma_hat = sample_triangular_distribution(alpha[4] * v**2 + alpha[5] * omega**2)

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

    return [x_final, y_final, theta_final]