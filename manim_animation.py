from manim import *
import numpy as np

class Flowylines(Scene):
    def construct(self):
        # Define a more flowy vector field function
        def flow_func(point):
            x, y, _ = point
            return np.array([
                0.3 * np.sin(y / 4 + self.time * 0.5),  # Horizontal flow influenced by vertical position and time
                0.2 * np.cos(x / 5 - self.time * 0.3),  # Vertical flow influenced by horizontal position and time
                0
            ])

        # Create the stream lines
        stream_lines = StreamLines(
            flow_func,
            stroke_width=2,
            max_anchors_per_line=30,
            color=interpolate_color(BLUE_D, GREEN_D, 0.5) # Subtle color
        )
        self.add(stream_lines)

        # Start the animation
        stream_lines.start_animation(warm_up=False, flow_speed=1)

        # Let the animation run for a while
        self.wait(10)

