# Canine Centrifuge (Wet-Dog Shake Analysis)

A reference-free Python computer vision pipeline that models a shaking wet dog as an unsteady-state centrifugal separator. 

Inspired by Dickerson, Mills, and Hu (2012), this script extracts oscillation frequency, normalized droplet ejection speed, and boundary-crossing shedding kinetics from slow-motion video without requiring physical sensors or calibration rulers in the frame.

## Methodology
* **Scale-Invariant Calibration:** Normalizes spatial measurements against the dog's pre-shake torso diameter (`D_px`) so ejection speeds are expressed in **torso-widths per second (`D/s`)**.
* **Rotational Shear & FFT:** Uses dense Farneback optical flow (`cv2.calcOpticalFlowFarneback`) inside the torso ROI to isolate rotational skin twist (`ω`) from whole-body sway, extracting the dominant shake frequency via a Hann-windowed, zero-padded FFT (`scipy.fft.rfft`).
* **Control-Volume Droplet Flux:** Combines MOG2 background subtraction, circularity filtering (`4πA/P² > 0.65`), and Hungarian multi-object tracking (`scipy.optimize.linear_sum_assignment`, $O(n^3)$) to measure droplets crossing a virtual offset boundary outside the fur coat.

## Known Limitations
* **2D Projection Occlusion:** Single-camera side footage hides droplets ejected directly toward or away from the lens inside the 2D torso bounding box.
* **Stationary ROI:** Assumes the animal plants its feet during the shake; whole-body walking introduces low-frequency drift (next step: dynamic object tracking via YOLOv8 Ultralytics).

## Quickstart
```bash
pip install opencv-python numpy scipy matplotlib imageio-ffmpeg
```
Edit `VIDEO_PATH` and `TORSO_ROI` at the top of `Canine-Centrifuge.py` and run the script.

## Reference
Dickerson, A. K., Mills, Z. G., & Hu, D. L. (2012). *Wet mammals shake at tuned frequencies to dry.* Journal of The Royal Society Interface, 9(77), 3208–3218. https://doi.org
