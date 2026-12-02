import math
from collections import deque


class EyeMovementDetector:

    def __init__(
        self,
        fixation_velocity=0.03, # Maximum velocity for fixation
        saccade_velocity=0.15,  # Minimum velocity for saccade
        fixation_duration=0.1,  # Minimum fixation duration (100 ms)
        saccade_duration=0.02   # Minimum saccade duration (20 ms)
    ):

        self.fixation_velocity = fixation_velocity
        self.saccade_velocity = saccade_velocity

        self.fixation_duration = fixation_duration
        self.saccade_duration = saccade_duration

        self.previous_gaze = None
        self.previous_timestamp = None

        self.history = deque(maxlen=30)

        self.current_state = "UNKNOWN"
        self.state_start = None

    def update(self, gaze, timestamp):

        if gaze is None:
            return self.current_state, 0.0, 0.0

        x, y = gaze

        # First sample
        if self.previous_gaze is None:

            self.previous_gaze = (x, y)
            self.previous_timestamp = timestamp
            self.state_start = timestamp

            return "UNKNOWN", 0.0, 0.0

        dt = timestamp - self.previous_timestamp

        if dt <= 0:
            return self.current_state, 0.0, 0.0

        # Calculate displacement
        dx = x - self.previous_gaze[0]
        dy = y - self.previous_gaze[1]

        distance = math.sqrt(dx**2 + dy**2)

        # Gaze velocity (normalized screen units / second)
        velocity = distance / dt

        self.history.append((timestamp, x, y, velocity))

        # Classify movement
        if velocity >= self.saccade_velocity:

            movement = "SACCADE"

        elif velocity <= self.fixation_velocity:

            movement = "FIXATION"

        else:

            movement = "UNCLASSIFIED"

        # Update movement duration
        if movement != self.current_state:

            self.current_state = movement
            self.state_start = timestamp

        duration = timestamp - self.state_start

        # Require minimum duration for fixation
        if movement == "FIXATION":

            if duration < self.fixation_duration:
                movement = "UNCLASSIFIED"

        # Require minimum duration for saccade
        elif movement == "SACCADE":

            if duration < self.saccade_duration:
                movement = "UNCLASSIFIED"

        self.previous_gaze = (x, y)
        self.previous_timestamp = timestamp

        return movement, velocity, duration
