import numpy as np
import cv2 as cv
import glob



def get_filenames(path,ext = '.png'):
    filenames = glob.glob(path + '*' + ext)
    filenames = sorted(filenames)
    return filenames


def get_frame_size(img):
    
    h, w = img.shape[:2]
    frameSize = (w,h)  #(1440,1080)
    
    return frameSize


def define_chess_vertices(chessboardSize,frameSize,size_of_chessboard_squares_mm):
    # termination criteria
    
    # prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
    objp = np.zeros((chessboardSize[0] * chessboardSize[1], 3), np.float32)
    objp[:,:2] = np.mgrid[0:chessboardSize[0],0:chessboardSize[1]].T.reshape(-1,2)
    
    objp = objp * size_of_chessboard_squares_mm
    
    return objp


def object_points_and_image_points(filenames,chessboardSize,frameSize,size_of_chessboard_squares_mm):
    
    objp = define_chess_vertices(chessboardSize,frameSize,size_of_chessboard_squares_mm)
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    # Arrays to store object points and image points from all the images.
    objpoints = [] # 3d point in real world space
    imgpoints = [] # 2d points in image plane.

    for filename in filenames:
        

        img = cv.imread(filename)
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

        # Find the chess board corners
        ret, corners = cv.findChessboardCorners(gray, chessboardSize, None)

        # If found, add object points, image points (after refining them)
        if ret == True:

            objpoints.append(objp)
            corners2 = cv.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
            imgpoints.append(corners)

            # Draw and display the corners
            #cv.drawChessboardCorners(img, chessboardSize, corners2, ret)
            #cv.imshow('img', img)
            #cv.waitKey(1000)
    
    return objpoints, imgpoints





#+cv.CALIB_FIX_K3 +_ cv.CALIB_ZERO_TANGENT_DIST+ , cv.CALIB_FIX_K3) , cv.CALIB_FIX_K3 cv.CALIB_FIX_K3



def calibrateCamera_with_groundPoints(objpoints, imgpoints, frameSize, k3 = True, p1p2 = True):
    
    if (k3 == True and p1p2 == True):
        ret, cameraMatrix, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, frameSize, None,
                                                                 4,None,None)
    if (k3 == False and p1p2 == True):
        ret, cameraMatrix, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, frameSize, None,
                                                                 4,None,None,cv.CALIB_FIX_K3)
    if (k3 == True and p1p2 == False):
        ret, cameraMatrix, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, frameSize, None,
                                                                 4,None,None,cv.CALIB_ZERO_TANGENT_DIST)
    if (k3 == False and p1p2 == False):
        ret, cameraMatrix, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, frameSize, None,
                                                                 4,None,None,cv.CALIB_ZERO_TANGENT_DIST + cv.CALIB_FIX_K3)
        
    
    print("Camera Calibration: ",ret)
    print("\nCamera Intrinsic Matrix: \n", cameraMatrix)
    print("\nCamera Distortion: \n", dist)
    print("\nRotation Vectors: \n", rvecs)
    print("\nTranslation Vectors: \n", tvecs)
    
    return ret, cameraMatrix, dist, rvecs, tvecs



def OptimalCameraMatrix_and_roi(cameraMatrix,dist,frameSize):
    
    ############## New Intrisic Camera Matrix #####################################################
       
    newCameraMatrix, roi = cv.getOptimalNewCameraMatrix(cameraMatrix, dist, frameSize, 1, frameSize)

    print("\nCamera Intrinsic Matrix: \n", newCameraMatrix)
    print("Region of Interest: \n", roi)

    return newCameraMatrix, roi


def undistort(img, cameraMatrix, dist, newCameraMatrix, roi):
    
    # Undistort
    dst = cv.undistort(img, cameraMatrix, dist, None, newCameraMatrix)
    return dst

def crop_image(dst,roi):
    # crop the image
    x, y, w, h = roi
    dst = dst[y:y+h, x:x+w]
    return dst

def undistort_with_remapping(img, cameraMatrix, dist, newCameraMatrix,frameSize):
    # Undistort with Remapping
    (h,w) = frameSize
    mapx, mapy = cv.initUndistortRectifyMap(cameraMatrix, dist, None, newCameraMatrix, (w,h), 5)
    dst = cv.remap(img, mapx, mapy, cv.INTER_LINEAR)
    return dst




def reprojection_error(objpoints,  imgpoints, cameraMatrix, dist, rvecs, tvecs):
    
    # Reprojection Error
    mean_error = 0

    for i in range(len(objpoints)):
        imgpoints2, _ = cv.projectPoints(objpoints[i], rvecs[i], tvecs[i], cameraMatrix, dist)
        error = cv.norm(imgpoints[i], imgpoints2, cv.NORM_L2)/len(imgpoints2)
        mean_error += error

    
    print( "total error: {}".format(mean_error/len(objpoints)) )
    mean_error = mean_error/len(objpoints)
    
    return mean_error


def cameraCalibration_from_list_of_ChessboardImages(filenames,
                                                    chessboardSize,
                                                    frameSize,
                                                    size_of_chessboard_squares_mm,
                                                    k3 = False,
                                                    p1p2=False):
    
    """
    Tempo di elaborazione di 100 immagini circa 5-10 minuti 
    
    
    filenames -> lista dei file immagine di calibrazione
    chessboardSize -> numero di celle della scacchiera di calibrazione per ciascuna dimensione Xy
    frameSize -> dimensione dell'immagine (height,width)
    size_of_chessboard_squares_mm -> dimensione in metri/cm/mm della scacchiera
    k3 -> False, il fit non lineare (Metodo di Zhang) fissa a k3 a 0 (si ignorano distorsioni radiali proporzionali alla sesta potenza di r = sqrt(X^2+Y^2)/Z)
    p1p2 -> False il fit non lineare ignora distorsioni tangenziali dovuti a tilt tra sensore e lente fotocamera
    
    """
    
    objpoints, imgpoints = object_points_and_image_points(filenames,
                                                          chessboardSize,
                                                          frameSize,
                                                          size_of_chessboard_squares_mm)
    
    if len(imgpoints) > 0 :
        
    
        ret, cameraMatrix, dist, rvecs, tvecs =  calibrateCamera_with_groundPoints(objpoints, 
                                                                                   imgpoints, 
                                                                                   frameSize,
                                                                                   k3 = False, 
                                                                                   p1p2=False)
    
        newCameraMatrix, roi = OptimalCameraMatrix_and_roi(cameraMatrix,
                                                           dist, 
                                                           frameSize)
        
    else:
        cameraMatrix = dist = rvecs = tvecs = newCameraMatrix = roi = []
        print("No calibration images found")
        
    """
    OUTPUT
    
    cameraMatrix, stima della matrice intrinseca delle immagini
    newCameraMatrix,  stima della matrice intrinseca delle immagini che considera contributo distorsione
    roi, regione per la quale la correzione della aberrazioni e' sufficientemente accurata
    
    dist -> array a tre componenti k1, k2, p1, p2, k3 del fit massima verosimiglianza implementato dal metodo di Zhang
                k1 parametro di distorsione radiale al quadrato
                k1 parametro di distorsione radiale alla quarta potenza
                p1, p2 parametri di distorsione tangenziale
                k3 parametro di distorsione radiale alla sesta potenza
                
    rvecs -> lista array angoli di rotazione tra sistema di riferimento "scacchiera" e fotocamera
                    (piu' interessante per calibrazione con punti a terra)
                    
    rvecs -> lista array angoli di traslazione tra sistema di riferimento "scacchiera" e fotocamera
                    (piu' interessante per calibrazione con punti a terra)
      
                                   
    
    Regola empirica per determinare la qualita' del fit -> roi maggiore possibile
                                                            matrici intrinseche molto simili tra loro
                                                            Analisi visuale delle immagini corrette con le funzioni undistort
        
    Situazione Auspicabile -> Scacchiere con fondo bianco, numero dispari di celle di colore Nero all'estremita'.
                               Determinare tutti i vertici nelle immagini riduce overfitting e artefatti nelle immagini
                               Con pochi punti di calibrazione (meno di 100 per immagine) suggerisco di imporre k3 = False
                          
    """
    
    return cameraMatrix, dist, rvecs, tvecs, newCameraMatrix, roi

