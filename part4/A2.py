import numpy as np
import math
import matplotlib.pyplot as plt
import cv2
from scipy.stats import norm, expon

# Importing PDF for normal distiribution form last task and sample normal distirbution
from A1 import prob_normal_distrubution, sample_normal_distribution

# class for robot for simulation, from Igor
class Robot:
    def __init__(self, initial_pose=np.zeros(3), a_max=0.5, alpha_max=0.5, dt=0.1, radius=0.1):
        self.pose = initial_pose
        self.v = 0.0
        self.w = 0.0
        self.des_v = 0.0
        self.des_w = 0.0
        self.a_max = a_max
        self.alpha_max = alpha_max
        self.dt = dt
        self.radius = radius

    def get_pose(self):
        return self.pose
    
    def get_vel(self):
        return [float(self.v), float(self.w)]

    def update_speed(self):
        dv = np.clip(self.des_v - self.v, -self.a_max * self.dt, self.a_max * self.dt)
        dw = np.clip(self.des_w - self.w, -self.alpha_max * self.dt, self.alpha_max * self.dt)
        
        self.v += dv
        self.w += dw
        
    def update_pose(self):
        x, y, theta = self.pose
        
        x_new = x + self.v * np.cos(theta) * self.dt
        y_new = y + self.v * np.sin(theta) * self.dt
        theta_new = theta + self.w * self.dt
        
        return np.array([x_new, y_new, theta_new])
    
# class for camera for simulation from Igor
class Camera:
    def __init__(self, width=640, height=480, meters_per_pixel=0.01):
        self.width = width
        self.height = height
        self.meters_per_pixel = meters_per_pixel
        
        self.image_center_x = self.width / 2
        self.image_center_y = self.height / 2

    def project_point(self, point_world):
        x_world, y_world = point_world[0], point_world[1]
        
        u = self.image_center_x + x_world / self.meters_per_pixel
        v = self.image_center_y - y_world / self.meters_per_pixel

        return (int(u), int(v))
    

# class for Renderer from Igor
class Renderer:
    def __init__(self, width, height):
        self.width = width
        self.height = height

    def render_image(self, objects):
        image = np.full((self.height, self.width, 3), (255, 255, 255), dtype=np.uint8)
        
        for obj_type, data in objects:
            if obj_type == 'line':
                p1, p2, color, thickness = data
                cv2.line(image, p1, p2, tuple(reversed(color)), thickness)
            elif obj_type == 'circle':
                center, radius, color, thickness = data
                cv2.circle(image, center, radius, tuple(reversed(color)), thickness)
            elif obj_type == 'robot':
                center, radius, color, theta = data
                cv2.circle(image, center, radius, tuple(reversed(color)), -1)
                
                end_point_x = center[0] + int(radius * np.cos(theta))
                end_point_y = center[1] - int(radius * np.sin(theta))
                cv2.line(image, center, (end_point_x, end_point_y), (0, 0, 0), 2)
            elif obj_type == 'text':
                text, position, font_scale, color, thickness = data
                cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 
                           font_scale, tuple(reversed(color)), thickness)
            
        return image
    
# All algorithms from labwork 2
class SensorModels:    
    def __init__(self, z_hit=0.01, z_short=0.1, z_max=0.1, z_rand=0.1, 
                 sigma_hit=0.2, lambda_short=0.05, z_max_range=2.0):
        # Intrinsic parameters
        self.z_hit = z_hit
        self.z_short = z_short
        self.z_max = z_max
        self.z_rand = z_rand
        self.sigma_hit = sigma_hit
        self.lambda_short = lambda_short
        self.z_max_range = z_max_range

    # P_hit is meassurment noise. sigma_hit is an instric noise parameter from the meassurment model
    def p_hit(self, z, z_star):
        # z is it the actual meassurment, and z_starr is the expected meassurment from ray casting

        if z < 0 or z > self.z_max_range:
            return 0.0 # if z are smaller than zero or bigger than max_range return 0. 
        
        # otherwise compute p_hit
        # calculate the normalization between 0 and z_max_range
        eta = 1.0 / (norm.cdf(self.z_max_range, z_star, self.sigma_hit) -
                     norm.cdf(0, z_star, self.sigma_hit))
        
        # return the probability via probability for normal distribution form assignment 1, expects variance therefore taking to the power to two
        prob = eta * prob_normal_distrubution(z - z_star, self.sigma_hit**2)
        return prob
    
    # p_short is errors due to unexpected objects
    def p_short(self, z, z_star):
        # z is it the actual meassurment, and z_starr is the expected meassurment from ray casting
        
        # if z are smaller than zero, or bigger than z_starr return 0.
        if z < 0 or z > z_star:
            return 0.0
        
        # otherwise compute p_short
        # normalization between 0 and z_max_range
        eta = 1.0 / (1.0 - np.exp(-self.lambda_short * z_star))

        # calculate probability
        prob = eta * self.lambda_short * np.exp(-self.lambda_short * z)
        return prob
    
    # errors due to failures to detect objects. Obstacel missed, sensor returns maximum value
    def p_max(self, z):
        # z is the actual meassurment
        
        if abs(z - self.z_max_range) < 0.01: # within a small tolerance
            return 1.0
        else:
            return 0.0
        
    # random unexplained noise. Can for example be phantom reading when bouncing of the wall
    def p_rand(self, z):
        # z is the actual meassurment
        if 0 <= z < self.z_max_range:
            return 1.0 / self.z_max_range
        return 0.0
    
    # beam range finder model
    def beam_range_finder_model(self, zt, xt, world_map, ray_caster):
    # zt is the laser range finder meassurment recived by the robot
    # xt represents the location we belive we're in
        
        # line 2
        q = 1.0

        # line 3,
        for reading in zt:
            z_k = reading['distance']
            angle = reading['angle']

            # line 4, compute expected meassurment z_k_star using ray_casting
            z_k_star = ray_caster(xt, angle, world_map)

            # line 5 and 6, probability
            p = (self.z_hit * self.p_hit(z_k, z_k_star) + 
                 self.z_short * self.p_short(z_k, z_k_star) +
                 self.z_max * self.p_max(z_k) +
                 self.z_rand * self.p_rand(z_k))
            
            # line 7
            q *= p 

        # line 8, return
        return q
        
    # likelihood field range finder model
    def likelihood_field_range_finder_model(self, zt, xt, likelihood_field, camera):
        # zt is the laser range finder meassurment recived by the robot
        # xt represents the location we belive we're in

        # line 2
        q = 1.0

        x, y, theta = xt

        # line 3
        for reading in zt:
            z_k = reading['distance']
            angle = reading['angle']
            
            # line 4
            if z_k >= self.z_max_range:
                continue
                
            # Sensor position in robot frame (assuming sensor at robot center)
            x_sens, y_sens = 0, 0
            theta_sens = angle
            
            # line 5 and 5. End point of measurement in world frame
            x_z_k = x + x_sens * np.cos(theta) - y_sens * np.sin(theta) + z_k * np.cos(theta + theta_sens)
            y_z_k = y + y_sens * np.cos(theta) + x_sens * np.sin(theta) + z_k * np.sin(theta + theta_sens)
            
            # Line 7. Find nearest occupied cell distance
            dist = self.get_nearest_obstacle_distance((x_z_k, y_z_k), likelihood_field)
            
            # line 8. Compute probability, prob_normal_distribution from A1 excepts variance therefore taing to the power to 2
            prob_hit = prob_normal_distrubution(dist, self.sigma_hit**2)
            prob_rand = self.z_rand / self.z_max_range
            
            q *= (self.z_hit * prob_hit + prob_rand)
        
        return q
    
    # helper function to get nearest obstacel distance in likelihood field range finder model
    def get_nearest_obstacle_distance(self, point, likelihood_field):
        if likelihood_field is None:
            return 0.0
        
        x, y = point
        # Simple implementation
        min_dist = float('inf')
        
        for wall in likelihood_field['lines']:
            dist = self.point_to_line_distance(point, wall['p1'], wall['p2'])
            min_dist = min(min_dist, dist)
        
        for circle in likelihood_field['circles']:
            dist = np.linalg.norm(np.array(point) - circle['center']) - circle['radius']
            min_dist = min(min_dist, abs(dist))
        
        return min_dist
    
    # Distance from point to a line, helper function to get nearest obstacl distance
    def point_to_line_distance(self, point, p1, p2):
        point = np.array(point)
        line_vec = p2 - p1
        point_vec = point - p1
        line_len = np.linalg.norm(line_vec)
        
        if line_len == 0:
            return np.linalg.norm(point_vec)
        
        line_unitvec = line_vec / line_len
        point_vec_scaled = point_vec / line_len
        t = np.dot(line_unitvec, point_vec_scaled)
        t = np.clip(t, 0.0, 1.0)
        
        nearest = p1 + t * line_vec
        return np.linalg.norm(point - nearest)
    
    # algorithm for landmark model with known correspondence
    def landmark_model_known_correspondence(self, f_i, c_i, xt, landmarks, sigma_r = 0.1, sigma_phi = 0.1, sigma_s = 0.05):
        # f_i is observed feature, c_i is correspondence, xt is robot pose, landmarks are map of landmarks
        # f_i consits of r, phi and s

        # line 2,  if c_i  = j, and j <= N (number of landmarks)
        # then the i-th feature observed at time t corresponds to the j-th landmark in the map
        j = c_i
        if j >= len(landmarks):
            return 0.0
        
        # extracting x, y coordinates for j-th landmark and signature
        landmark = landmarks[j]
        m_j_x, m_j_y = landmark['position']
        s_j = landmark['signature']

        # robot pose
        x, y, theta = xt

        # line 3, expected range
        r_hat = np.sqrt((m_j_x - x)**2 + (m_j_y - y)**2)

        #line 4, expected bearing, - theta because angel relative to where the robot is facing
        phi_hat = np.arctan2(m_j_y - y, m_j_x - x) - theta

        # normalize angel between [-pi, pi]
        phi_hat = np.arctan2(np.sin(phi_hat), np.cos(phi_hat))

        # extracing feature
        r_i, phi_i, s_i = f_i

        # line 5, compute probality
        q = (prob_normal_distrubution(r_i - r_hat, sigma_r) *
             prob_normal_distrubution(phi_i - phi_hat, sigma_phi) *
             prob_normal_distrubution(s_i - s_j, sigma_s))
        
        # line 6, return 6
        return q
    
    # algorithm sample landmark model known correspondence
    def sample_landmark_model_known_correspondence(self, f_i, c_i, landmarks, sigma_r=0.1, sigma_phi=0.1):
    # f_i is observed feature, c_i is correspondence,  f_i consits of r, phi and s, landmarks are map of landmarks

        # line 2
        j = c_i
        if j >= len(landmarks):
            return np.array([0.0, 0.0, 0.0])
        
        # # extracting x, y coordinates for j-th landmark and signature
        landmark = landmarks[j]
        m_j_x, m_j_y = landmark['position']
        
        # extracing feature
        r_i, phi_i, s_i = f_i

        # line 3, gamma_hat, sample random bearing around landmark
        gamma_hat = np.random.uniform(0, 2* np.pi)

        # line 4 and 5, add gaussian noise to meassurments
        r_hat = r_i + sample_normal_distribution(sigma_r)
        phi_hat = phi_i + sample_normal_distribution(sigma_phi)

        # line 6, 7 and 8 Compute robot pose
        x = m_j_x + r_hat * np.cos(gamma_hat)
        y = m_j_y + r_hat * np.sin(gamma_hat)
        theta = gamma_hat - np.pi - phi_hat
        
        # Normalize theta
        theta = np.arctan2(np.sin(theta), np.cos(theta))
        
        # line 9 return
        return np.array([x, y, theta])
    
    # algorithm learn instrinsic parameters, goal is to identiy instrinsic paramters that maximises the likelihood,
    # of the reference dataset Z = {z_i} with associsated postionts X ={x_i} and a map
    def learn_instrinsic_parameters(self, Z, X, world_map, ray_caster, max_iterations=50):
        # printing information when function is called on
        print('LEARNING INSTRINSIC PARAMETERS:')
        print('Start paramteters:')
        print(f'z_hit: {self.z_hit:.3f}, z_short: {self.z_short:.3f}')
        print(f'z_max: {self.z_max:.3f}, z_rand: {self.z_rand:.3f}')
        print(f'sigma_hit: {self.sigma_hit:.3f}, lambda_short: {self.lambda_short:.3f}')

        # preventing divison by zero, and having a minimum mixtrue weight
        MIN_SIGMA = 0.02
        MIN_WEIGHTS = 0.001

        # line 2 and 3
        for iteration in range(max_iterations):
            # store different probability
            e_hit_list = []
            e_short_list = []
            e_max_list = []
            e_rand_list = []
            z_star_list = []
            z_list =[]

            for z_i, x_i  in zip(Z,X):
                # get expected meassurments
                # forward facing sensor
                angle = 0
                z_star_i = ray_caster(x_i, angle, world_map)

                #line 4, compute normalization
                        # Compute normalization
                eta_inv = (self.p_hit(z_i, z_star_i) +
                          self.p_short(z_i, z_star_i) +
                          self.p_max(z_i) +
                          self.p_rand(z_i))
                
                if eta_inv > 0:
                    eta = 1.0 / eta_inv
                else:
                    eta = 0.0
                
                # line 6-9 calculate different e's
                e_hit = eta * self.p_hit(z_i, z_star_i)
                e_short = eta * self.p_short(z_i, z_star_i)
                e_max = eta * self.p_max(z_i)
                e_rand = eta * self.p_rand(z_i)

                # saving them in the lists
                e_hit_list.append(e_hit)
                e_short_list.append(e_short)
                e_max_list.append(e_max)
                e_rand_list.append(e_rand)
                z_star_list.append(z_star_i)
                z_list.append(z_i)

            # updatign parameters
            # number of samples
            n_samples = len(Z)

            # line 10-13
            self.z_hit = max(MIN_WEIGHTS, np.sum(e_hit_list) / n_samples)
            self.z_short = max(MIN_WEIGHTS, np.sum(e_short_list) / n_samples)
            self.z_max = max(MIN_WEIGHTS, np.sum(e_max_list) / n_samples)
            self.z_rand = max(MIN_WEIGHTS, np.sum(e_rand_list) / n_samples)

            total_weight = self.z_hit + self.z_short + self.z_max + self.z_rand
            if total_weight > 0:
                self.z_hit /= total_weight
                self.z_short /= total_weight
                self.z_max /= total_weight
                self.z_rand /= total_weight
            
            # line 14. Update sigma_hit
            numerator = np.sum([e * (z - z_s)**2 for e, z, z_s in 
                               zip(e_hit_list, z_list, z_star_list)])
            denominator = np.sum(e_hit_list)
            if denominator > 0:
                new_sigma = np.sqrt(numerator / denominator)
                self.sigma_hit = max(MIN_SIGMA, new_sigma)
            
            # Line 15. Update lambda_short
            numerator = np.sum(e_short_list)
            denominator = np.sum([e * z for e, z in zip(e_short_list, z_list)])
            if denominator > 0:
                self.lambda_short = numerator / denominator

        print('Final learned parameters:')
        print(f'z_hit= {self.z_hit:.3f}, z_short= {self.z_short:.3f}')
        print(f'z_max= {self.z_max:.3f}, z_rand= {self.z_rand:.3f}')
        print(f'sigma_hit= {self.sigma_hit:.3f}, lambda_short= {self.lambda_short:.3f}')
        
        # Line 16, return the parameters
        return {
            'z_hit': self.z_hit,
            'z_short': self.z_short,
            'z_max': self.z_max,
            'z_rand': self.z_rand,
            'sigma_hit': self.sigma_hit,
            'lambda_short': self.lambda_short
        }
    
# class for Simulating the robot, and all the sensor models, based on Igor's,
# but added the sensormodel from SensorModels class implemented for this labwork
class Simulator:
    # Most form Igor
    def __init__(self, robot_init_pose, cam_params, time_step, world_map):
        self.camera = Camera(**cam_params)
        self.robot = Robot(**robot_init_pose)
        self.renderer = Renderer(self.camera.width, self.camera.height)
        self.dt = time_step

        self.lidar_max_range = 2.0
        self.lidar_angle_step = np.radians(5.0)  # 5 degrees for visualization
        self.lidar_angles = np.arange(-np.pi/2, np.pi/2, self.lidar_angle_step)
        
        self.world_map = world_map
        
        # Sensor models, added from the class
        self.sensor_models = SensorModels(z_max_range=self.lidar_max_range)
        
        
        # Store landmarks (circles as landmarks)
        self.landmarks = []
        for i, circle in enumerate(world_map['circles']):
            self.landmarks.append({
                'id': i,
                'position': circle['center'],
                'signature': float(np.sum(circle['color'])) / 3.0  # Average color as signature
            })

    # from Igor
    def _is_colliding_with_circle(self, robot_pos, robot_radius, circle_pos, circle_radius):
        distance = np.linalg.norm(robot_pos - circle_pos)
        return distance < (robot_radius + circle_radius)

    #from Igor
    def _is_colliding_with_line(self, robot_pos, robot_radius, p1, p2):
        line_vec = p2 - p1
        p_to_p1_vec = robot_pos - p1
        
        line_length_sq = np.dot(line_vec, line_vec)
        if line_length_sq == 0: 
            return np.linalg.norm(p_to_p1_vec) < robot_radius
        
        t = np.dot(p_to_p1_vec, line_vec) / line_length_sq
        t = np.clip(t, 0.0, 1.0)
        
        closest_point = p1 + t * line_vec
        
        distance = np.linalg.norm(closest_point - robot_pos)
        
        return distance < robot_radius

    # from Igor
    def _check_collision(self, next_robot_pose):
        next_pos = next_robot_pose[:2]
        
        for circle in self.world_map['circles']:
            if self._is_colliding_with_circle(next_pos, self.robot.radius, circle['center'], circle['radius']):
                return True
        
        for line in self.world_map['lines']:
            if self._is_colliding_with_line(next_pos, self.robot.radius, line['p1'], line['p2']):
                return True
                
        return False
    
    # from Igor
    def _get_line_circle_intersection(self, ray_start, ray_direction, circle_center, circle_radius, max_dist):
        m = ray_direction
        c = ray_start - circle_center
        
        a = np.dot(m, m)
        b = 2 * np.dot(m, c)
        C = np.dot(c, c) - circle_radius**2
        
        delta = b**2 - 4*a*C
        
        if delta < 0:
            return None
            
        t1 = (-b + np.sqrt(delta)) / (2*a)
        t2 = (-b - np.sqrt(delta)) / (2*a)
        
        t_min = min(t1, t2)
        t_max = max(t1, t2)

        if t_min > 0 and t_min <= max_dist:
            return ray_start + t_min * ray_direction
        elif t_max > 0 and t_max <= max_dist:
            return ray_start + t_max * ray_direction
        
        return None    
    
    def _get_line_line_intersection(self, p1, p2, p3, p4):
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3
        x4, y4 = p4

        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if den == 0:
            return None
            
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / den

        if 0 < t < 1 and 0 < u < 1: #added to not detect infinitive walls
            intersection_point = np.array([x1 + t * (x2 - x1), y1 + t * (y2 - y1)])
            return intersection_point
        
        return None
    
    # Ray casting for a singele beam - used by sensor model
    def ray_cast_single(self, pose, angle, world_map):
        
        robot_pos = pose[:2]
        robot_theta = pose[2]
        
        ray_angle = robot_theta + angle
        ray_direction = np.array([np.cos(ray_angle), np.sin(ray_angle)])
        
        min_dist = self.lidar_max_range
        
        for wall in world_map['lines']:
            intersection = self._get_line_line_intersection(
                robot_pos, robot_pos + ray_direction * self.lidar_max_range, 
                wall['p1'], wall['p2'])
            if intersection is not None:
                dist = np.linalg.norm(intersection - robot_pos)
                if dist < min_dist:
                    min_dist = dist
        
        for circle in world_map['circles']:
            intersection = self._get_line_circle_intersection(
                robot_pos, ray_direction, circle['center'], 
                circle['radius'], self.lidar_max_range)
            if intersection is not None:
                dist = np.linalg.norm(intersection - robot_pos)
                if dist < min_dist:
                    min_dist = dist
        
        return min_dist
    
    # From Igor
    def get_lidar(self):
        robot_pos = self.robot.pose[:2]
        robot_theta = self.robot.pose[2]
        
        lidar_readings = []
        
        for angle in self.lidar_angles:
            ray_angle = robot_theta + angle
            ray_direction = np.array([np.cos(ray_angle), np.sin(ray_angle)])
            
            closest_point = None
            min_dist = float('inf')
            hit_color = None

            for wall in self.world_map['lines']:
                intersection = self._get_line_line_intersection(robot_pos, robot_pos + ray_direction * self.lidar_max_range,wall['p1'], wall['p2'])
                if intersection is not None:
                    dist = np.linalg.norm(intersection - robot_pos)
                    if dist < min_dist:
                        min_dist = dist
                        closest_point = intersection
                        hit_color = wall['color']
            
            for circle in self.world_map['circles']:
                intersection = self._get_line_circle_intersection(robot_pos, ray_direction, circle['center'],circle['radius'], self.lidar_max_range)
                if intersection is not None:
                    dist = np.linalg.norm(intersection - robot_pos)
                    if dist < min_dist:
                        min_dist = dist
                        closest_point = intersection
                        hit_color = circle['color']

            if closest_point is not None:
                lidar_readings.append({
                    'angle': float(angle),
                    'distance': float(min_dist),
                    'point_world': closest_point,
                    'color': hit_color.tolist()
                })
            else:
                # No hit - add beam at max range
                lidar_readings.append({
                    'angle': float(angle),
                    'distance': float(self.lidar_max_range),
                })
        
        return lidar_readings

    # Based on Igor's but added to show liDAR rays in simulation
    def _get_render_data(self, lidar_data=None):
        render_data = []

        # Render walls
        for wall in self.world_map['lines']:
            color = wall['color'].tolist()
            p1_proj = self.camera.project_point(wall['p1'])
            p2_proj = self.camera.project_point(wall['p2'])
            render_data.append(('line', (p1_proj, p2_proj, color, 2)))
        
        # Render circles/landmarks
        for obstacle in self.world_map['circles']:
            color = obstacle['color'].tolist()
            center_proj = self.camera.project_point(obstacle['center'])
            radius_proj = int(obstacle['radius'] / self.camera.meters_per_pixel)
            render_data.append(('circle', (center_proj, radius_proj, color, -1)))

        # Render LiDAR rays        
            robot_pos = self.robot.pose[:2]
            robot_proj = self.camera.project_point(robot_pos)
            robot_theta = self.robot.pose[2]
            
            for reading in lidar_data:
                angle = reading['angle']
                dist = reading['distance']
                
                # Calculate end point in world coordinates
                ray_angle = robot_theta + angle
                end_x = robot_pos[0] + dist * np.cos(ray_angle)
                end_y = robot_pos[1] + dist * np.sin(ray_angle)
                end_proj = self.camera.project_point((end_x, end_y))
                
                # Simple color scheme: blue for hits, gray for misses
                if 'point_world' in reading:
                    ray_color = (0, 0, 255)  # Blue for hits
                else:
                    ray_color = (180, 180, 180)  # Gray for misses
                
                render_data.append(('line', (robot_proj, end_proj, ray_color, 1)))

        # Render robot
        pos_x, pos_y, theta = self.robot.pose
        robot_center_proj = self.camera.project_point((pos_x, pos_y))
        robot_radius_proj = int(self.robot.radius / self.camera.meters_per_pixel)
        render_data.append(('robot', (robot_center_proj, robot_radius_proj, (0, 255, 0), theta)))

        return render_data

    # Based on Igor's 
    def step(self, des_v, des_w):
        self.robot.des_v = des_v
        self.robot.des_w = des_w
        
        self.robot.update_speed()
        
        next_robot_pose = self.robot.update_pose()
        
        if not self._check_collision(next_robot_pose):
            self.robot.pose = next_robot_pose
        else:
            self.robot.v = 0
            self.robot.w = 0

        lidar_data = self.get_lidar()
        
        
        render_data = self._get_render_data(lidar_data)
        rendered_img = self.renderer.render_image(render_data)

        return rendered_img, lidar_data
    
    # compute the beam model likelihood algorithm
    def compute_beam_model_likelihood(self, lidar_data):
        likelihood = self.sensor_models.beam_range_finder_model(
            lidar_data, self.robot.pose, self.world_map, self.ray_cast_single)
        
        # Store for visualization
        self.current_likelihood = likelihood
        
        print('Beam Range Finder Model')
        print(f'Current pose: x={ self.robot.pose[0]:.2f}, y={ self.robot.pose[1]:.2f}, theta= {self.robot.pose[2]:.1f}')
        print(f'Likelihood p(z|x,m) = q = {likelihood:.6e}')
        
    # compute field model likelihood
    def compute_field_model_likelihood(self, lidar_data):
        likelihood = self.sensor_models.likelihood_field_range_finder_model(
            lidar_data, self.robot.pose, self.world_map, self.camera)
        
        # Store for visualization
        self.current_likelihood = likelihood
        
        print('Likelihood Field Range Finder Model')
        print(f'Current pose: x= {self.robot.pose[0]:.2f}, y= {self.robot.pose[1]:.2f}, theta= {self.robot.pose[2]:.1f}')
        print(f'Likelihood p(z|x,m) = q = {likelihood:.6e}')

    # Reset sensor model parameters to default
    def reset_sensor_parameters(self):
        self.sensor_models.z_hit = 0.01
        self.sensor_models.z_short = 0.011
        self.sensor_models.z_max = 0.011
        self.sensor_models.z_rand = 0.011
        self.sensor_models.sigma_hit = 0.01
        self.sensor_models.lambda_short = 0.05
        print('Parameters Reset to Defaults')

    # Collect data and learn parameters
    def learn_parameters_from_data(self):
        print('Collecting Training Data')
        
        # Simulate some measurements at current pose
        Z = []
        X = []
        
        # Get current forward measurement
        z = self.ray_cast_single(self.robot.pose, 0, self.world_map)
        Z.append(z)
        X.append(self.robot.pose.copy())
        
        # Add some noise to create training samples
        for _ in range(50):
            noise_z = z + np.random.normal(0, 0.1)
            noise_z = np.clip(noise_z, 0, self.lidar_max_range)
            Z.append(noise_z)
            X.append(self.robot.pose.copy())
        
        # Learn parameters
        params = self.sensor_models.learn_instrinsic_parameters(Z, X, self.world_map, self.ray_cast_single)
        
    # test landmark model with known correspondence
    def test_landmark_model(self):
        if len(self.landmarks) == 0:
            print('No landmarks available!')
            return
        
        print(f'Landmark Model Known Correspondence')
        print(f'Robot pose: x= {self.robot.pose[0]:.2f}, y= {self.robot.pose[1]:.2f}, theta= {self.robot.pose[2]:.1f}')
        print(f'Number of landmarks: {len(self.landmarks)}')
        
        # Test with first landmark
        for i, landmark in enumerate(self.landmarks):
            x, y, theta = self.robot.pose
            lm_x, lm_y = landmark['position']
            
            # Compute observed feature
            r_obs = np.sqrt((lm_x - x)**2 + (lm_y - y)**2)
            phi_obs = np.arctan2(lm_y - y, lm_x - x) - theta
            phi_obs = np.arctan2(np.sin(phi_obs), np.cos(phi_obs))
            s_obs = landmark['signature']
            
            f_i = (r_obs, phi_obs, s_obs)
            
            # Add some noise
            f_i_noisy = (r_obs + np.random.normal(0, 0.05), 
                        phi_obs + np.random.normal(0, 0.05), 
                        s_obs + np.random.normal(0, 5))
            
            likelihood = self.sensor_models.landmark_model_known_correspondence(
                f_i_noisy, i, self.robot.pose, self.landmarks)
            
            print(f'Landmark {i}: position=({lm_x:.2f}, {lm_y:.2f})')
            print(f'Range: {r_obs:.2f}m, Bearing: {phi_obs:.1f}')
            print(f'Likelihood: {likelihood:.6e}')
    
    # sample poses using landmark meassurments
    def sample_poses_from_landmark(self, num_samples=10):
        if len(self.landmarks) == 0:
            print('No landmarks available!')
            return
        
        print(f'Sample Landmark Model Known Correspondence')
        print(f'True robot pose: x= {self.robot.pose[0]:.2f}, y= {self.robot.pose[1]:.2f}, theta= {self.robot.pose[2]:.1f}')
        
        # Use first visible landmark
        landmark = self.landmarks[0]
        x, y, theta = self.robot.pose
        lm_x, lm_y = landmark['position']
        
        # Compute observed feature
        r_obs = np.sqrt((lm_x - x)**2 + (lm_y - y)**2)
        phi_obs = np.arctan2(lm_y - y, lm_x - x) - theta
        phi_obs = np.arctan2(np.sin(phi_obs), np.cos(phi_obs))
        s_obs = landmark['signature']
        
        f_i = (r_obs, phi_obs, s_obs)
        
        print(f'Sampling {num_samples} poses from landmark observation:')
        print(f'Landmark position: ({lm_x:.2f}, {lm_y:.2f})')
        print(f'Observed: range= {r_obs:.2f}m, bearing= {phi_obs:.1f}')
        print('Sampled poses:')
        
        for i in range(num_samples):
            sampled_pose = self.sensor_models.sample_landmark_model_known_correspondence(
                f_i, 0, self.landmarks)
            print(f'Sample {i+1}: x={sampled_pose[0]:.2f}, y={sampled_pose[1]:.2f}, theta= {sampled_pose[2]:.1f}')

# from Igor only added color on the beams that hit
def render_lidar_data(lidar_data, max_range, resolution):
    img_width, img_height = int(2.1*max_range/resolution), int(2.1*max_range/resolution)
    image = np.full((img_height, img_width, 3), (255, 255, 255), dtype=np.uint8)
    center = (img_width // 2, img_height // 2)

    for reading in lidar_data:
        dist = reading['distance']
        angle = reading['angle']
        
        # Use color if available (hit), otherwise no view
        if 'color' in reading:
            color = reading['color']
        else:
            continue
            
        
        point_x = int(center[0] + dist / resolution * np.cos(angle - np.pi/2))
        point_y = int(center[1] + dist / resolution * np.sin(angle - np.pi/2))
        
        # Draw line from center to point
        cv2.circle(image, (point_x, point_y), 2, tuple(reversed(color)), -1)

    cv2.circle(image, center, 10, (0, 255, 0), -1)

    line_length = 10
    end_x = int(center[0] + line_length * np.cos(0 - np.pi/2))
    end_y = int(center[1] + line_length * np.sin(0 - np.pi/2))
    cv2.line(image, center, (end_x, end_y), (0, 0, 0), 2)

    return image

if __name__ == '__main__':

    world_map = {'lines': [], 'circles': []}
        
    # map from labwork2
    walls = [
        (( -4.0, -4.0), ( 4.0, -4.0), (0, 0, 0)), # outer wall
        ((  4.0, -4.0), ( 4.0,  4.0), (0, 0, 0)), # outter wall
        ((  4.0,  4.0), (-4.0,  4.0), (0, 0, 0)), # outter wall
        (( -4.0,  4.0), (-4.0, -4.0), (0, 0, 0)), #outer wall
        ((  -2.5,  1.0), ( -2.5,  2.0), (0, 0, 0)), # random wall, cross left
        ((  -3,  1.5), ( -2,  1.5), (0, 0, 0)), # random wall, cross left
        (( -2.0, -0.5), (-1.0, -0.5), (0, 0, 0)), # line from left to middel
        (( -2.0, -0.5), (-2.0, -4), (0, 0, 0)),  # linde down from left to bottom
        (( 2.0, -0.5), (1.0, -0.5), (0, 0, 0)), # line from right to middel
        (( 2.0, -0.5), (2.0, -4), (0, 0, 0)),  # line down from right to bottom
        (( 0.0, 4.0), (1.5, 2.5), (0,0,0)), # line on the top wall going a bit down
        ((4.0, 1.5), (3.0, 1.5), (0,0,0)), # line picking out from the outter right wall
        ((3.5, -3.0), (3.0,-2.5), (0,0,0)), # first line of cross in bottom right corner
        ((3.5,-2.5), (3.0,-3.0), (0,0,0)) # second line of the cross in botttom right corner

            

    ]
        
    circles = [
        (( 3.0,  -3.3,  0.1), (  0,   0, 200)), # cat 1
        (( 3.2,  -3.3,  0.1), (  0, 200, 200)), # cat 2
        ((0.0, 3.5,  0.1), (200,   0, 200)), # cat 3
    ]
        
    for p1_world, p2_world, color in walls:
        world_map['lines'].append({'p1': np.array(p1_world), 'p2': np.array(p2_world), 'color': np.array(color)})
            
    for circle, color in circles:
        x, y, r = circle
        world_map['circles'].append({'center': np.array([x, y]), 'radius': r, 'color': np.array(color)})
        
    camera_params = {'width' : 800,
                    'height': 800,
                    'meters_per_pixel': 0.01}
        
    time_step = 0.1

    robot_params = {
        'initial_pose': np.array([0.0, -2.0, np.pi/2]),
        'a_max': 0.5,
        'alpha_max': 0.5,
        'dt': time_step,
        'radius': 0.15
    }

    sim = Simulator(robot_params, camera_params, time_step, world_map)

    des_v, des_w = 0.0, 0.0

    # Print how to use
    print('To move the robot in the simulation us w-s-a-d')
    print('To stop the robot, pres h, to reset the drone press r')
    print('To reset the parameters z_hit, z_short and so on press p')
    print('Press 1 for beam model likelihood, 2 for field model likelihood')
    print('Press 3 to learn_instrinsic_parameters from data')
    print('Press 4 to use landmark_model_known_correspondence')
    print(' Press 5 to sample_landmark_model_known_correspondence')
        
    while True:
        rendered_img, lidar_data = sim.step(des_v, des_w)

        rendered_lidar = render_lidar_data(lidar_data, sim.lidar_max_range, sim.camera.meters_per_pixel)
        cv2.imshow('LiDAR View', cv2.cvtColor(rendered_lidar, cv2.COLOR_RGB2BGR))
        cv2.imshow('TEL310: Probabilistic Robotics Lab', cv2.cvtColor(rendered_img, cv2.COLOR_RGB2BGR))

        key = cv2.waitKey(int(1000 * time_step / 2))

        # Movement controls
        if key == ord('w'): des_v += 0.1
        elif key == ord('s'): des_v -= 0.1
        elif key == ord('a'): des_w += 0.1
        elif key == ord('d'): des_w -= 0.1
        elif key == ord('h'): des_w = des_v = 0
        elif key == ord('r'): 
            des_v = des_w = 0.0
            sim.robot.pose = np.array([0.0, -2.0, np.pi/2])

        elif key == ord('p'):
            sim.reset_sensor_parameters()
            
        # Mode selection
        elif key == ord('1'):
            sim.compute_beam_model_likelihood(lidar_data)

        elif key == ord('2'):
            sim.compute_field_model_likelihood(lidar_data)
    
        elif key == ord('3'):
            sim.current_likelihood = None
            sim.learn_parameters_from_data()
        elif key == ord('4'):
            sim.current_likelihood = None
            sim.test_landmark_model()
        elif key == ord('5'):
            sim.current_likelihood = None
            sim.sample_poses_from_landmark()
            
        elif key == ord('q'): 
            break

    cv2.destroyAllWindows()