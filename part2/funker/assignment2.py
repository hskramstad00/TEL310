##############################################################################################
# Probabilistic Robotics Lab - TEL310
# Implements all sensor models from Labwork 2
##############################################################################################

import numpy as np
import cv2
from scipy.stats import norm, expon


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

class SensorModels:
    # All algorithms from labwork 2
    
    def __init__(self, z_hit=0.01, z_short=0.011, z_max=0.011, z_rand=0.011, 
                 sigma_hit=0.01, lambda_short=0.05, z_max_range=2.0):
        # Intrinsic parameters
        self.z_hit = z_hit
        self.z_short = z_short
        self.z_max = z_max
        self.z_rand = z_rand
        self.sigma_hit = sigma_hit
        self.lambda_short = lambda_short
        self.z_max_range = z_max_range
            
    def p_hit(self, z, z_star):
        #small meassurment noise

        if z < 0 or z > self.z_max_range:
            return 0.0
        
        eta = 1.0 / (norm.cdf(self.z_max_range, z_star, self.sigma_hit) - 
                     norm.cdf(0, z_star, self.sigma_hit))

        prob = eta * norm.pdf(z, z_star, self.sigma_hit)
        return prob
    
    def p_short(self, z, z_star):
        # errors due to unexpected objects
        if z < 0 or z > z_star:
            return 0.0
        
        eta = 1.0 / (1.0 - np.exp(-self.lambda_short * z_star))
        prob = eta * self.lambda_short * np.exp(-self.lambda_short * z)
        return prob
    
    def p_max(self, z):
        # Errors due to failures to detect objects
        if abs(z - self.z_max_range) < 0.01:  # Within tolerance
            return 1.0
        return 0.0
    
    def p_rand(self, z):
        # random unexplained noise
        if 0 <= z < self.z_max_range:
            return 1.0 / self.z_max_range
        return 0.0
    
    def beam_range_finder_model(self, zt, xt, world_map, ray_caster):
        # Beam range finder model
        q = 1.0
        
        for reading in zt:
            z_k = reading['distance']
            angle = reading['angle']
            
            # Compute expected measurement z_k_star using ray casting
            z_k_star = ray_caster(xt, angle, world_map)
            
            # Mixed probability model
            p = (self.z_hit * self.p_hit(z_k, z_k_star) +
                 self.z_short * self.p_short(z_k, z_k_star) +
                 self.z_max * self.p_max(z_k) +
                 self.z_rand * self.p_rand(z_k))
            
            q *= p
        
        return q
    
    def likelihood_field_range_finder_model(self, zt, xt, likelihood_field, camera):
        # Likelihood field range finder model
        q = 1.0
        x, y, theta = xt
        
        for reading in zt:
            z_k = reading['distance']
            angle = reading['angle']
            
            if z_k >= self.z_max_range:
                continue
            
            # Sensor position in robot frame (assuming sensor at robot center)
            x_sens, y_sens = 0, 0
            theta_sens = angle
            
            # End point of measurement in world frame
            x_z_k = x + x_sens * np.cos(theta) - y_sens * np.sin(theta) + z_k * np.cos(theta + theta_sens)
            y_z_k = y + y_sens * np.cos(theta) + x_sens * np.sin(theta) + z_k * np.sin(theta + theta_sens)
            
            # Find nearest occupied cell distance
            dist = self._get_nearest_obstacle_distance((x_z_k, y_z_k), likelihood_field)
            
            # Compute probability
            prob_hit = norm.pdf(dist, 0, self.sigma_hit)
            prob_rand = self.z_rand / self.z_max_range
            
            q *= (self.z_hit * prob_hit + prob_rand)
        
        return q
    
    def _get_nearest_obstacle_distance(self, point, likelihood_field):
        # helper function to get the nearest distane to obstacle from likelihood field
        if likelihood_field is None:
            return 0.0
        
        x, y = point
        # Simple implementation - in practice would use pre-computed field
        min_dist = float('inf')
        
        for wall in likelihood_field['lines']:
            dist = self._point_to_line_distance(point, wall['p1'], wall['p2'])
            min_dist = min(min_dist, dist)
        
        for circle in likelihood_field['circles']:
            dist = np.linalg.norm(np.array(point) - circle['center']) - circle['radius']
            min_dist = min(min_dist, abs(dist))
        
        return min_dist
    
    def _point_to_line_distance(self, point, p1, p2):
        # Distance from point to a line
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
    
    def landmark_model_known_correspondence(self, f_i, c_i, xt, landmarks, sigma_r=0.1, sigma_phi=0.1, sigma_s=0.05):
        # Algorithm for landmark meassurment with known correspondence
        # f_i obersrved feature, c_i corresponce, x_t robot pose, landamakrs are map of landmarks
        j = c_i
        if j >= len(landmarks):
            return 0.0
        
        landmark = landmarks[j]
        m_j_x, m_j_y = landmark['position']
        s_j = landmark['signature']
        
        x, y, theta = xt
        
        # Expected range and bearing
        r_hat = np.sqrt((m_j_x - x)**2 + (m_j_y - y)**2)
        phi_hat = np.arctan2(m_j_y - y, m_j_x - x) - theta
        
        # Normalize angle to [-pi, pi]
        phi_hat = np.arctan2(np.sin(phi_hat), np.cos(phi_hat))
        
        r_i, phi_i, s_i = f_i
        
        # Compute probability
        q = (norm.pdf(r_i - r_hat, 0, sigma_r) *
             norm.pdf(phi_i - phi_hat, 0, sigma_phi) *
             norm.pdf(s_i - s_j, 0, sigma_s))
        
        return q
    
    def sample_landmark_model_known_correspondence(self, f_i, c_i, landmarks, 
                                                   sigma_r=0.1, sigma_phi=0.1):
        # Sample poses from landmark meassurment, return the samplesd pose
        j = c_i
        if j >= len(landmarks):
            return np.array([0.0, 0.0, 0.0])
        
        landmark = landmarks[j]
        m_j_x, m_j_y = landmark['position']
        
        r_i, phi_i, s_i = f_i
        
        # Sample random bearing around landmark
        gamma_hat = np.random.uniform(0, 2 * np.pi)
        
        # Add noise to measurements
        r_hat = r_i + np.random.normal(0, sigma_r)
        phi_hat = phi_i + np.random.normal(0, sigma_phi)
        
        # Compute robot pose
        x = m_j_x + r_hat * np.cos(gamma_hat)
        y = m_j_y + r_hat * np.sin(gamma_hat)
        theta = gamma_hat - np.pi - phi_hat
        
        # Normalize theta
        theta = np.arctan2(np.sin(theta), np.cos(theta))
        
        return np.array([x, y, theta])
    
    def learn_intrinsic_parameters(self, Z, X, world_map, ray_caster, max_iterations=50):
        # Learn instrinsic, parameters, z is a list of meassurments, 
        # X is a list of robot poses corresponding to meassurments
        print("\n=== Learning Intrinsic Parameters ===")
        print(f"Initial parameters:")
        print(f"  z_hit={self.z_hit:.3f}, z_short={self.z_short:.3f}")
        print(f"  z_max={self.z_max:.3f}, z_rand={self.z_rand:.3f}")
        print(f"  sigma_hit={self.sigma_hit:.3f}, lambda_short={self.lambda_short:.3f}")

        MIN_SIGMA = 0.02 # Preventing division by zero
        MIN_WEIGHTS = 0.001 #Minimum mixture weight
        
        for iteration in range(max_iterations):
            # E-step: compute responsibilities
            e_hit_list = []
            e_short_list = []
            e_max_list = []
            e_rand_list = []
            z_star_list = []
            z_list = []
            
            for z_i, x_i in zip(Z, X):
                # Get expected measurement
                angle = 0  # Assuming forward-facing sensor
                z_star_i = ray_caster(x_i, angle, world_map)
                
                # Compute normalization
                eta_inv = (self.p_hit(z_i, z_star_i) +
                          self.p_short(z_i, z_star_i) +
                          self.p_max(z_i) +
                          self.p_rand(z_i))
                
                if eta_inv > 0:
                    eta = 1.0 / eta_inv
                else:
                    eta = 0.0
                
                # Calculate responsibilities
                e_hit = eta * self.p_hit(z_i, z_star_i)
                e_short = eta * self.p_short(z_i, z_star_i)
                e_max = eta * self.p_max(z_i)
                e_rand = eta * self.p_rand(z_i)
                
                e_hit_list.append(e_hit)
                e_short_list.append(e_short)
                e_max_list.append(e_max)
                e_rand_list.append(e_rand)
                z_star_list.append(z_star_i)
                z_list.append(z_i)
            
            # M-step: update parameters
            n_samples = len(Z)
            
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
            
            # Update sigma_hit
            numerator = np.sum([e * (z - z_s)**2 for e, z, z_s in 
                               zip(e_hit_list, z_list, z_star_list)])
            denominator = np.sum(e_hit_list)
            if denominator > 0:
                new_sigma = np.sqrt(numerator / denominator)
                self.sigma_hit = max(MIN_SIGMA, new_sigma)
            
            # Update lambda_short
            numerator = np.sum(e_short_list)
            denominator = np.sum([e * z for e, z in zip(e_short_list, z_list)])
            if denominator > 0:
                self.lambda_short = numerator / denominator
            
            if iteration % 10 == 0:
                print(f"\nIteration {iteration}:")
                print(f"  z_hit={self.z_hit:.3f}, z_short={self.z_short:.3f}")
                print(f"  sigma_hit={self.sigma_hit:.3f}, lambda_short={self.lambda_short:.3f}")
        
        print("\n=== Final Learned Parameters ===")
        print(f"  z_hit={self.z_hit:.3f}, z_short={self.z_short:.3f}")
        print(f"  z_max={self.z_max:.3f}, z_rand={self.z_rand:.3f}")
        print(f"  sigma_hit={self.sigma_hit:.3f}, lambda_short={self.lambda_short:.3f}")
        
        return {
            'z_hit': self.z_hit,
            'z_short': self.z_short,
            'z_max': self.z_max,
            'z_rand': self.z_rand,
            'sigma_hit': self.sigma_hit,
            'lambda_short': self.lambda_short
        }

class Simulator:
    def __init__(self, robot_init_pose, cam_params, time_step, world_map):
        self.camera = Camera(**cam_params)
        self.robot = Robot(**robot_init_pose)
        self.renderer = Renderer(self.camera.width, self.camera.height)
        self.dt = time_step

        self.lidar_max_range = 2.0
        self.lidar_angle_step = np.radians(5.0)  # 5 degrees for visualization
        self.lidar_angles = np.arange(-np.pi/2, np.pi/2, self.lidar_angle_step)
        
        self.world_map = world_map
        
        # Sensor models
        self.sensor_models = SensorModels(z_max_range=self.lidar_max_range)
        
        # Visualization mode
        self.viz_mode = 0  # 0: normal, 1: beam model, 2: field model, etc.
        self.show_rays = True
        self.current_likelihood = None  # For displaying likelihood in visualization
        
        # Store landmarks (circles as landmarks for Exercise 4)
        self.landmarks = []
        for i, circle in enumerate(world_map['circles']):
            self.landmarks.append({
                'id': i,
                'position': circle['center'],
                'signature': float(np.sum(circle['color'])) / 3.0  # Average color as signature
            })

    def _is_colliding_with_circle(self, robot_pos, robot_radius, circle_pos, circle_radius):
        distance = np.linalg.norm(robot_pos - circle_pos)
        return distance < (robot_radius + circle_radius)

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

    def _check_collision(self, next_robot_pose):
        next_pos = next_robot_pose[:2]
        
        for circle in self.world_map['circles']:
            if self._is_colliding_with_circle(next_pos, self.robot.radius, circle['center'], circle['radius']):
                return True
        
        for line in self.world_map['lines']:
            if self._is_colliding_with_line(next_pos, self.robot.radius, line['p1'], line['p2']):
                return True
                
        return False
    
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
    
    def ray_cast_single(self, pose, angle, world_map):
        # Ray casting for a singele beam - used by sensor model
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
                intersection = self._get_line_line_intersection(
                    robot_pos, robot_pos + ray_direction * self.lidar_max_range, 
                    wall['p1'], wall['p2'])
                if intersection is not None:
                    dist = np.linalg.norm(intersection - robot_pos)
                    if dist < min_dist:
                        min_dist = dist
                        closest_point = intersection
                        hit_color = wall['color']
            
            for circle in self.world_map['circles']:
                intersection = self._get_line_circle_intersection(
                    robot_pos, ray_direction, circle['center'], 
                    circle['radius'], self.lidar_max_range)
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

        # Render LiDAR rays if enabled
        if self.show_rays and lidar_data is not None:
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

        # Add mode text
        mode_text = self._get_mode_text()
        render_data.append(('text', (mode_text, (10, 30), 0.7, (0, 0, 0), 2)))
        
        # Add likelihood text for modes 1 and 2
        if self.viz_mode in [1, 2]:
            likelihood_text = self._get_likelihood_text()
            if likelihood_text:
                render_data.append(('text', (likelihood_text, (10, 60), 0.6, (0, 0, 0), 2)))

        return render_data
    
    def _get_mode_text(self):
        modes = {
            0: "Normal View (Press 1-5 for models)",
            1: "Mode 1: Beam Range Finder Model",
            2: "Mode 2: Likelihood Field Model",
            3: "Mode 3: Learn Parameters",
            4: "Mode 4: Landmark Model",
            5: "Mode 5: Sample Landmark Poses"
        }
        return modes.get(self.viz_mode, "Unknown Mode")
    
    def _get_likelihood_text(self):
        """Get likelihood text for display"""
        if hasattr(self, 'current_likelihood') and self.current_likelihood is not None:
            log_likelihood = np.log(self.current_likelihood) if self.current_likelihood > 0 else -np.inf
            return f"q = {self.current_likelihood:.3e}  (log q = {log_likelihood:.2f})"
        return ""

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
        
        # Continuously update likelihood when in modes 1 or 2
        if self.viz_mode == 1:
            # Beam model - compute likelihood continuously
            self.current_likelihood = self.sensor_models.beam_range_finder_model(
                lidar_data, self.robot.pose, self.world_map, self.ray_cast_single)
        elif self.viz_mode == 2:
            # Field model - compute likelihood continuously
            self.current_likelihood = self.sensor_models.likelihood_field_range_finder_model(
                lidar_data, self.robot.pose, self.world_map, self.camera)
        
        render_data = self._get_render_data(lidar_data)
        rendered_img = self.renderer.render_image(render_data)

        return rendered_img, lidar_data
    
    def compute_beam_model_likelihood(self, lidar_data):
        # Compute and display the beam model likelihood
        likelihood = self.sensor_models.beam_range_finder_model(
            lidar_data, self.robot.pose, self.world_map, self.ray_cast_single)
        
        # Store for visualization
        self.current_likelihood = likelihood
        
        print(f"\n=== Beam Range Finder Model ===")
        print(f"Current pose: x={self.robot.pose[0]:.2f}, y={self.robot.pose[1]:.2f}, θ={np.degrees(self.robot.pose[2]):.1f}°")
        print(f"Likelihood p(z|x,m) = q = {likelihood:.6e}")
        print(f"Log-likelihood = {np.log(likelihood) if likelihood > 0 else -np.inf:.2f}")
        
    def compute_field_model_likelihood(self, lidar_data):
        """Compute and display field model likelihood"""
        likelihood = self.sensor_models.likelihood_field_range_finder_model(
            lidar_data, self.robot.pose, self.world_map, self.camera)
        
        # Store for visualization
        self.current_likelihood = likelihood
        
        print(f"\n=== Likelihood Field Range Finder Model ===")
        print(f"Current pose: x={self.robot.pose[0]:.2f}, y={self.robot.pose[1]:.2f}, θ={np.degrees(self.robot.pose[2]):.1f}°")
        print(f"Likelihood p(z|x,m) = q = {likelihood:.6e}")
        print(f"Log-likelihood = {np.log(likelihood) if likelihood > 0 else -np.inf:.2f}")

    def reset_sensor_parameters(self):
        # Reset sensor model parameters to default
        self.sensor_models.z_hit = 0.7
        self.sensor_models.z_short = 0.1
        self.sensor_models.z_max = 0.1
        self.sensor_models.z_rand = 0.1
        self.sensor_models.sigma_hit = 0.1
        self.sensor_models.lambda_short = 0.5
        print("\n=== Parameters Reset to Defaults ===")
        print(f"  z_hit=0.700, z_short=0.100")
        print(f"  z_max=0.100, z_rand=0.100")
        print(f"  sigma_hit=0.100, lambda_short=0.500")
    
    def learn_parameters_from_data(self):
        """Collect data and learn parameters"""
        print("\n=== Collecting Training Data ===")
        print("Move the robot around to collect measurements...")
        print("Data will be collected for parameter learning.")
        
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
        params = self.sensor_models.learn_intrinsic_parameters(Z, X, self.world_map, self.ray_cast_single)
        
    def test_landmark_model(self):
        """Test landmark model with known correspondence"""
        if len(self.landmarks) == 0:
            print("No landmarks available!")
            return
        
        print(f"\n=== Landmark Model (Known Correspondence) ===")
        print(f"Robot pose: x={self.robot.pose[0]:.2f}, y={self.robot.pose[1]:.2f}, θ={np.degrees(self.robot.pose[2]):.1f}°")
        print(f"Number of landmarks: {len(self.landmarks)}")
        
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
            
            print(f"\nLandmark {i}: position=({lm_x:.2f}, {lm_y:.2f})")
            print(f"  Range: {r_obs:.2f}m, Bearing: {np.degrees(phi_obs):.1f}°")
            print(f"  Likelihood: {likelihood:.6e}")
    
    def sample_poses_from_landmark(self, num_samples=10):
        # sample poses using landmark meassurments
        if len(self.landmarks) == 0:
            print("No landmarks available!")
            return
        
        print(f"\n=== Sample Landmark Model (Known Correspondence) ===")
        print(f"True robot pose: x={self.robot.pose[0]:.2f}, y={self.robot.pose[1]:.2f}, θ={np.degrees(self.robot.pose[2]):.1f}°")
        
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
        
        print(f"\nSampling {num_samples} poses from landmark observation:")
        print(f"Landmark position: ({lm_x:.2f}, {lm_y:.2f})")
        print(f"Observed: range={r_obs:.2f}m, bearing={np.degrees(phi_obs):.1f}°")
        print("\nSampled poses:")
        
        for i in range(num_samples):
            sampled_pose = self.sensor_models.sample_landmark_model_known_correspondence(
                f_i, 0, self.landmarks)
            print(f"  Sample {i+1}: x={sampled_pose[0]:.2f}, y={sampled_pose[1]:.2f}, θ={np.degrees(sampled_pose[2]):.1f}°")

def render_lidar_data(lidar_data, max_range, resolution):
    img_width, img_height = int(2.1*max_range/resolution), int(2.1*max_range/resolution)
    image = np.full((img_height, img_width, 3), (255, 255, 255), dtype=np.uint8)
    center = (img_width // 2, img_height // 2)

    for reading in lidar_data:
        dist = reading['distance']
        angle = reading['angle']
        
        # Use color if available (hit), otherwise gray (no hit)
        if 'color' in reading:
            color = reading['color']
        else:
            color = [150, 150, 150]  # Gray for non-hits
        
        point_x = int(center[0] + dist / resolution * np.cos(angle - np.pi/2))
        point_y = int(center[1] + dist / resolution * np.sin(angle - np.pi/2))
        
        # Draw line from center to point
        cv2.line(image, center, (point_x, point_y), tuple(reversed(color)), 1)
        cv2.circle(image, (point_x, point_y), 2, tuple(reversed(color)), -1)

    cv2.circle(image, center, 10, (0, 255, 0), -1)

    line_length = 10
    end_x = int(center[0] + line_length * np.cos(0 - np.pi/2))
    end_y = int(center[1] + line_length * np.sin(0 - np.pi/2))
    cv2.line(image, center, (end_x, end_y), (0, 0, 0), 2)

    return image

if __name__ == "__main__":

    world_map = {'lines': [], 'circles': []}
    
    # Original environment from SET-Prob.py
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
        (( 1.5,  1.5,  0.1), (  0,   0, 200)),
        ((-1.5,  1.5,  0.1), (  0, 200, 200)),
        ((-1.5, -1.5,  0.1), (200,   0, 200)),
        (( 1.5, -1.5,  0.1), (200,   0,   0))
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

    print("=" * 60)
    print("TEL310 - Probabilistic Robotics Labwork 2")
    print("=" * 60)
    print("\nControls:")
    print("  Movement: W/S (forward/backward), A/D (turn left/right)")
    print("  H - Stop robot")
    print("  R - Reset robot position")
    print("  T - Toggle ray visualization")
    print("  P - Reset sensor parameters to defaults") 
    print("\nSensor Models (press number keys):")
    print("  1 - Beam Range Finder Model (computes likelihood)")
    print("  2 - Likelihood Field Model (computes likelihood)")
    print("  3 - Learn Intrinsic Parameters (runs EM algorithm)")
    print("  4 - Landmark Model with Known Correspondence")
    print("  5 - Sample Poses from Landmark Model")
    print("  0 - Return to normal view")
    print("\n  Q - Quit")
    print("=" * 60)

    des_v, des_w = 0.0, 0.0
    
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
        elif key == ord('t'):
            sim.show_rays = not sim.show_rays
            print(f"Ray visualization: {'ON' if sim.show_rays else 'OFF'}")
        elif key == ord('p'):
            sim.reset_sensor_parameters()
        
        # Mode selection
        elif key == ord('0'):
            sim.viz_mode = 0
            sim.current_likelihood = None
            print("\nSwitched to Normal View")
        elif key == ord('1'):
            sim.viz_mode = 1
            print("\n=== Beam Range Finder Model ===")
            print("Likelihood will update continuously as you move!")
            print("(Watch the top of the window)")
        elif key == ord('2'):
            sim.viz_mode = 2
            print("\n=== Likelihood Field Range Finder Model ===")
            print("Likelihood will update continuously as you move!")
            print("(Watch the top of the window)")
        elif key == ord('3'):
            sim.viz_mode = 3
            sim.current_likelihood = None
            sim.learn_parameters_from_data()
        elif key == ord('4'):
            sim.viz_mode = 4
            sim.current_likelihood = None
            sim.test_landmark_model()
        elif key == ord('5'):
            sim.viz_mode = 5
            sim.current_likelihood = None
            sim.sample_poses_from_landmark()
        
        elif key == ord('q'): 
            break

    cv2.destroyAllWindows()