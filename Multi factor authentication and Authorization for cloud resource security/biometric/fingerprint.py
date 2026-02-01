import cv2
import numpy as np

def match_fingerprints(img1_path, img2_path, match_threshold=20):
    img1 = cv2.imread(img1_path, 0)
    img2 = cv2.imread(img2_path, 0)
    if img1 is None or img2 is None:
        return False
    # Initialize ORB detector
    orb = cv2.ORB_create()
    # Find keypoints and descriptors
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)
    if des1 is None or des2 is None:
        return False
    # Brute-Force matcher with Hamming distance
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    # Sort matches by distance
    matches = sorted(matches, key=lambda x: x.distance)
    # Count good matches (distance < 50)
    good_matches = [m for m in matches if m.distance < 50]
    # Return True if enough good matches
    return len(good_matches) >= match_threshold 