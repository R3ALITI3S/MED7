import numpy as np
from collections import deque


class EyeMovementClassifier:

    def __init__(self):
        self.previous_gaze = None
        self.previous_time = None

        self.fixation_threshold = 30.0 # Maximum gaze velocity for fixation
        self.saccade_threshold = 100.0 # Minimum gaze velocity for saccade

        self.pursuit_target_velocity = 5.0 # Minimum target velocity for pursuit
        self.pursuit_error = 2.0 # Maximum distance between gaze and target
        self.pursuit_alignment = 0.8 # Directional agreement between gaze and target

    def classify(self, timestamp, gaze, target=None,
                 previous_target=None):

        if gaze is None:
            self.previous_gaze = None
            self.previous_time = None
            return "INVALID", 0.0

        gaze = np.asarray(gaze, dtype=float)

        if self.previous_gaze is None:
            self.previous_gaze = gaze
            self.previous_time = timestamp
            return "UNKNOWN", 0.0

        dt = timestamp - self.previous_time

        if dt <= 0:
            return "UNKNOWN", 0.0

        gaze_velocity = (
            gaze - self.previous_gaze
        ) / dt

        speed = np.linalg.norm(gaze_velocity)

        result = "UNKNOWN"

        # Detect rapid eye movement
        if speed >= self.saccade_threshold:
            result = "SACCADE"

        # Detect fixation or smooth pursuit
        elif speed <= self.fixation_threshold:

            if target is not None and previous_target is not None:

                target = np.asarray(target, dtype=float)
                previous_target = np.asarray(
                    previous_target, dtype=float
                )

                target_velocity = (
                    target - previous_target
                ) / dt

                target_speed = np.linalg.norm(
                    target_velocity
                )

                error = np.linalg.norm(gaze - target)

                if target_speed >= self.pursuit_target_velocity:
                    alignment = np.dot(
                        gaze_velocity, target_velocity
                    ) / (
                        np.linalg.norm(gaze_velocity)
                        * target_speed + 1e-9
                    )

                    if (error <= self.pursuit_error
                            and alignment >= self.pursuit_alignment):
                        result = "SMOOTH_PURSUIT"
                    else:
                        result = "UNKNOWN"

                else:
                    result = "FIXATION"

            else:
                result = "FIXATION"

        self.previous_gaze = gaze
        self.previous_time = timestamp

        return result, speed
