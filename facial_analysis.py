import cv2


# =========================================================
# FACE DETECTOR
# =========================================================

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)


# =========================================================
# EYE DETECTOR
# =========================================================

EYE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_eye.xml"
)


# =========================================================
# SMILE DETECTOR
# =========================================================

SMILE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_smile.xml"
)


# =========================================================
# ANALYZE FRAME
# =========================================================

def analyze_frame(frame):

    """
    Analyze visible facial cues from a webcam frame.

    This does NOT determine psychological confidence
    or a person's mental/emotional state.
    """

    if frame is None:

        return {
            "face_count": 0,
            "eye_count": 0,
            "smile_detected": False,
            "observation": "No frame received"
        }


    # -----------------------------------------------------
    # CONVERT TO GRAYSCALE
    # -----------------------------------------------------

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )


    # -----------------------------------------------------
    # DETECT FACE
    # -----------------------------------------------------

    faces = FACE_CASCADE.detectMultiScale(

        gray,

        scaleFactor=1.1,

        minNeighbors=5,

        minSize=(60, 60)

    )


    face_count = len(faces)


    # Default values

    eye_count = 0

    smile_detected = False


    # -----------------------------------------------------
    # ANALYZE EACH FACE
    # -----------------------------------------------------

    for (x, y, w, h) in faces:

        face_gray = gray[
            y:y + h,
            x:x + w
        ]


        # -------------------------------------------------
        # EYES
        # -------------------------------------------------

        eyes = EYE_CASCADE.detectMultiScale(

            face_gray,

            scaleFactor=1.1,

            minNeighbors=5,

            minSize=(20, 20)

        )


        eye_count += len(eyes)


        # -------------------------------------------------
        # SMILE
        # -------------------------------------------------

        smiles = SMILE_CASCADE.detectMultiScale(

            face_gray,

            scaleFactor=1.7,

            minNeighbors=20,

            minSize=(25, 25)

        )


        if len(smiles) > 0:

            smile_detected = True


    # -----------------------------------------------------
    # CREATE OBSERVATION
    # -----------------------------------------------------

    if face_count == 0:

        observation = (
            "No face detected"
        )

    elif face_count > 1:

        observation = (
            "Multiple faces detected"
        )

    elif smile_detected:

        observation = (
            "Face clearly visible; "
            "smile-related facial cue detected"
        )

    elif eye_count >= 2:

        observation = (
            "Face clearly visible; "
            "eyes detected"
        )

    else:

        observation = (
            "Face clearly visible"
        )


    # -----------------------------------------------------
    # RETURN RESULT
    # -----------------------------------------------------

    return {

        "face_count": face_count,

        "eye_count": eye_count,

        "smile_detected": smile_detected,

        "observation": observation

    }


# =========================================================
# CAMERA TEST
# =========================================================

def main():

    camera = cv2.VideoCapture(0)


    if not camera.isOpened():

        print(
            "Unable to open camera."
        )

        return


    print(
        "================================"
    )

    print(
        "MOCKMATE AI - FACIAL ANALYSIS"
    )

    print(
        "================================"
    )

    print(
        "Camera started."
    )

    print(
        "Press Q to close."
    )


    while True:

        success, frame = camera.read()


        if not success:

            print(
                "Unable to read camera frame."
            )

            break


        result = analyze_frame(
            frame
        )


        # -------------------------------------------------
        # DRAW FACE BOXES
        # -------------------------------------------------

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )


        faces = FACE_CASCADE.detectMultiScale(

            gray,

            scaleFactor=1.1,

            minNeighbors=5,

            minSize=(60, 60)

        )


        for (x, y, w, h) in faces:

            cv2.rectangle(

                frame,

                (x, y),

                (x + w, y + h),

                (0, 255, 0),

                2

            )


        # -------------------------------------------------
        # DISPLAY OBSERVATION
        # -------------------------------------------------

        cv2.putText(

            frame,

            result["observation"],

            (20, 40),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (255, 255, 255),

            2

        )


        cv2.imshow(

            "MockMate AI - Facial Analysis",

            frame

        )


        if cv2.waitKey(1) & 0xFF == ord("q"):

            break


    camera.release()

    cv2.destroyAllWindows()


    print(
        "Camera closed."
    )


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":

    main()