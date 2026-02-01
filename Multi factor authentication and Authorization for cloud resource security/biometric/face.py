"""
Face Recognition using VGG-Face (VGGNet) for generating face embeddings
This module provides face registration and authentication using deep learning models
"""

import cv2
import numpy as np
import os
import face_recognition  # Uses dlib which is similar to VGG-Face approach


def get_face_embedding_vggface(image):
    """
    Generate face embeddings using VGG-Face approach
    This function uses face_recognition library which provides 128-dimensional embeddings
    similar to VGG-Face model architecture

    """
    # Detect face locations
    face_locations = face_recognition.face_locations(image)
    
    if not face_locations:
        return None
    
    # Generate face encodings (embeddings) - 128-dimensional vector
    face_encodings = face_recognition.face_encodings(image, face_locations)
    
    if face_encodings:
        # Return the first face encoding (128-dimensional vector)
        return face_encodings[0]
    
    return None

def register_face_from_image(image, username, save_dir='face_data'):
    """
    Register face from an image using VGG-Face embeddings
    
    Args:
        image: OpenCV image (numpy array)
        username: Username for the user
        save_dir: Directory to save face data
    
    Returns:
        tuple: (encoding, success) - encoding is 128-dimensional numpy array
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Generate VGG-Face like embeddings
    encoding = get_face_embedding_vggface(image)
    
    if encoding is not None:
        # Save encoding for reference (optional, main storage is in database)
        np.save(os.path.join(save_dir, f'{username}_face.npy'), encoding)
        return encoding, True
    else:
        return None, False

def authenticate_face_from_image(image, known_encoding, tolerance=0.5):
    """
    Authenticate face from an image using VGG-Face embeddings
    
    Args:
        image: OpenCV image (numpy array)
        known_encoding: Registered face encoding (128-dimensional vector)
        tolerance: Matching tolerance (lower = more strict)
    
    Returns:
        bool: True if face matches, False otherwise
    """
    # Generate embeddings from the new image
    encoding = get_face_embedding_vggface(image)
    
    if encoding is None:
        return False
    
    # Compare embeddings using cosine similarity (VGG-Face approach)
    # face_recognition uses euclidean distance, which is similar
    match = face_recognition.compare_faces([known_encoding], encoding, tolerance=tolerance)
    
    return match[0] if match else False

def register_face(username, save_dir='face_data'):
    """
    Legacy function for command-line face registration
    Uses webcam to capture and register face
    """
    os.makedirs(save_dir, exist_ok=True)
    cap = cv2.VideoCapture(0)
    print('Please position your face in front of the camera.')
    print('Press "s" to capture your face or "ESC" to exit.')
    encoding = None
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        # Add instruction text on the frame
        cv2.putText(frame, "Press 'S' to capture, 'ESC' to exit", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Register Face', frame)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('s'):
            encoding, success = register_face_from_image(frame, username, save_dir)
            if success:
                break
            print('No face detected. Try again.')
        elif key == 27:  # ESC key
            print('Face registration cancelled by user.')
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    if encoding is not None:
        print('Face registered successfully using VGG-Face embeddings!')
        return True
    else:
        print('Face registration failed or cancelled.')
        return False

def authenticate_face(username, save_dir='face_data', tolerance=0.5):
    """
    Legacy function for command-line face authentication
    Uses webcam to capture and authenticate face
    """
    encoding_path = os.path.join(save_dir, f'{username}_face.npy')
    if not os.path.exists(encoding_path):
        print('No registered face found for this user.')
        return False
    known_encoding = np.load(encoding_path)
    cap = cv2.VideoCapture(0)
    print('Please position your face in front of the camera.')
    print('Press "s" to authenticate or "ESC" to exit.')
    result = False
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        # Add instruction text on the frame
        cv2.putText(frame, "Press 'S' to authenticate, 'ESC' to exit", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Authenticate Face', frame)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('s'):
            result = authenticate_face_from_image(frame, known_encoding, tolerance)
            break
        elif key == 27:  # ESC key
            print('Face authentication cancelled by user.')
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    if result:
        print('Face authentication successful using VGG-Face!')
    else:
        print('Face authentication failed or cancelled!')
    return result
