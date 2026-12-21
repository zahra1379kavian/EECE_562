"""Use the previous RTMW-L and pretrained AllTracker pipelines on the new AP clips."""

from scenes import setup

setup()
import landmarks
import track_sway


if __name__ == '__main__':
    landmarks.main()
    track_sway.main()
