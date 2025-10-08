#!/usr/bin/env python3

from PyQt5 import QtCore, QtGui, QtWidgets
from python_qt_binding import loadUi

import cv2
import sys
import numpy as np

class My_App(QtWidgets.QMainWindow):

    def __init__(self):
        super(My_App, self).__init__()
        loadUi("./SIFT_app.ui", self)

        self._cam_id = 0
        self._cam_fps = 30
        self._is_cam_enabled = False
        self._is_template_loaded = False
        self.img = None

        self.browse_button.clicked.connect(self.SLOT_browse_button)
        self.toggle_cam_button.clicked.connect(self.SLOT_toggle_camera)

        self._camera_device = cv2.VideoCapture(self._cam_id)
        self._camera_device.set(3, 320)
        self._camera_device.set(4, 240)

		# Timer used to trigger the camera for matching
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self.SLOT_query_camera)
        self._timer.setInterval(1000 / self._cam_fps)




    def SLOT_browse_button(self):
        dlg = QtWidgets.QFileDialog()
        dlg.setFileMode(QtWidgets.QFileDialog.ExistingFile)
        if dlg.exec_():
            self.template_path = dlg.selectedFiles()[0]

        # Load the image template in grayscale + color copy
        self.img = cv2.imread(self.template_path, cv2.IMREAD_GRAYSCALE)
        self.original_img = cv2.imread(self.template_path)
       
        # Create SIFT detector and compute the keypoints/descriptors
        self.sift = cv2.SIFT_create()
        self.kp_image, self.desc_image = self.sift.detectAndCompute(self.img,None)

        # Setup FLANN (fast library for approximate nearest neighbors)
        index_params = dict(algorithm=0, trees=5)
        search_params = dict()
        self.flann = cv2.FlannBasedMatcher(index_params,search_params)


        pixmap = QtGui.QPixmap(self.template_path)
        self.template_label.setPixmap(
            pixmap.scaled(
                self.template_label.width(),
                self.template_label.height(),
                QtCore.Qt.KeepAspectRatio,         
                QtCore.Qt.SmoothTransformation     
            )           
        )
        print("Loaded template image file: " + self.template_path)



    # Source: stackoverflow.com/questions/34232632/
    def convert_cv_to_pixmap(self, cv_img):
        cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        height, width, channel = cv_img.shape
        bytesPerLine = channel * width
        q_img = QtGui.QImage(cv_img.data, width, height, 
					 bytesPerLine, QtGui.QImage.Format_RGB888)
        return QtGui.QPixmap.fromImage(q_img)
        
    def SLOT_query_camera(self):
        ret, frame = self._camera_device.read()

        # Detect SIFT keypoints in live webcam 
        grayframe = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp_grayframe, desc_grayframe = self.sift.detectAndCompute(grayframe, None)

        # Match descriptors between template and webcam using FLANN KNN (finds the closest descriptor matches)
        matches = self.flann.knnMatch(self.desc_image, desc_grayframe, k=2)

        # Keeps only good matches
        good_points  = []
        for m,n in matches:
            if m.distance < 0.6 * n.distance:
                good_points.append(m)

        
        # For lines that point to key elements

        #img3 = cv2.drawMatches(self.original_img, self.kp_image, frame, kp_grayframe, good_points, None)
        
        # Show the composite ONLY on the right label
        #piximap = self.convert_cv_to_pixmap(img3)
        #self.live_image_label.setPixmap(
            #piximap.scaled(
                #self.live_image_label.width(),
                #self.live_image_label.height(),
                #QtCore.Qt.IgnoreAspectRatio,          
                #QtCore.Qt.SmoothTransformation
            #)
        #)

        homography = frame.copy()

        #Homography
        # If enough good points, estimate homography
        if len(good_points) > 10:
            # Extracting the matched points
            query_pts=np.float32([self.kp_image[m.queryIdx].pt for m in good_points]).reshape(-1,1,2)
            train_pts = np.float32([kp_grayframe[m.trainIdx].pt for m in good_points]).reshape(-1,1,2)
            
            # RANSAC robust estimation of perspective transform
            matrix, mask = cv2.findHomography(query_pts, train_pts, cv2.RANSAC, 5.0)
            matches_mask = mask.ravel().tolist()

            # Prespective Transform
            h,w = self.img.shape
            pts = np.float32([[0, 0], [0, h], [w, h], [w, 0]]).reshape(-1, 1, 2)
            dst = cv2.perspectiveTransform(pts, matrix)

            # Draw outline of template location on webcam frame
            cv2.polylines(homography, [np.int32(dst)], True, (255,0,0),3)

        pixmap = self.convert_cv_to_pixmap(homography)
        self.live_image_label.setPixmap(pixmap)


    def SLOT_toggle_camera(self):
        if self._is_cam_enabled:
            self._timer.stop()
            self._is_cam_enabled = False
            self.toggle_cam_button.setText("&Enable camera")
        else:
            self._timer.start()
            self._is_cam_enabled = True
            self.toggle_cam_button.setText("&Disable camera")
        if not self._camera_device.isOpened():
            QtWidgets.QMessageBox.critical(self, "Camera", "Could not open camera 0")



if __name__ == "__main__":
	app = QtWidgets.QApplication(sys.argv)
	myApp = My_App()
	myApp.show()
	sys.exit(app.exec_())
