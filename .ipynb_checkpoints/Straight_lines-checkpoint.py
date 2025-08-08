import numpy as np
import cv2 as cv
import glob
import random
import pandas as pd
import scipy.stats




###############################################
# La funzione restituisce set di punti trasformati secondo parametri intrinseci e di distorsione (cameraMatrix e dist)

def undistortLine(df, cameraMatrix, dist, cm):
    vec_x = np.zeros(len(df))
    vec_y = np.zeros(len(df))
    
    for i in range(0,len(df)):
        
        x = df['X'][i]
        y = df['Y'][i]
    
        #cv.undistortPoints((x,y),cameraMatrix,dist)
    
        new_x = cv.undistortPoints(np.array([x,y],dtype=np.float32),cameraMatrix,dist)[0][0][0]
        new_y = cv.undistortPoints(np.array([x,y],dtype=np.float32),cameraMatrix,dist)[0][0][1]
    
        
        new_x = cm[0][0]*(new_x)+cm[0][2]
        new_y = cm[1][1]*(new_y)+cm[1][2]
        
        vec_x[i] = new_x
        vec_y[i] = new_y
    
    return vec_x, vec_y

###############################################
# La funzione restituisce set di punti trasformati secondo parametri intrinseci e di distorsione (cameraMatrix e dist)
# Le coordinate sono relative, le distanza sono espresse come frazioni della focale del sistema

def undistortLineRelative(df, cameraMatrix, dist):
    vec_x = np.zeros(len(df))
    vec_y = np.zeros(len(df))
    
    for i in range(0,len(df)):
        
        x = df['X'][i]
        y = df['Y'][i]
    
        #cv.undistortPoints((x,y),cameraMatrix,dist)
    
        new_x = cv.undistortPoints(np.array([x,y],dtype=np.float32),cameraMatrix,dist)[0][0][0]
        new_y = cv.undistortPoints(np.array([x,y],dtype=np.float32),cameraMatrix,dist)[0][0][1]
    
        
        #new_x = cm[0][0]*(new_x)+cm[0][2]
        #new_y = cm[1][1]*(new_y)+cm[1][2]
        
        vec_x[i] = new_x
        vec_y[i] = new_y
    
    return vec_x, vec_y

######################################################
#### Funzione che rimuove la distorsione nelle immagini (o trasforma immagini)

def undistort(img, cameraMatrix, dist, newCameraMatrix):
    dst = cv.undistort(img, cameraMatrix, dist, None, newCameraMatrix)
    return dst

#########################################################
#### Funzione che costruisce la matrice intrinseca a partire da "guess" iniziale

def defineMatrix(fx,fy,cx,cy):
    return np.array([[fx,0,cx],[0,fy,cy],[0,0,1]])


#########################################################
#### Funzione che genera lista di dataframe per ciascuna linea tracciata sul dataset

def get_list_of_lines(names_df):
    list_df = list()
    for name in names_df:
        df = pd.read_excel(name)
        list_df.append(df)
    return list_df


#########################################################
#### Funzione che calcola la funzione di costo per gli ordini inferiori (k1 e k2)
#### Generalizzabile a ordini superiori, se necessario

def compute_CostFunction(list_df,k1_min,k1_max,k2_min,k2_max,step,cameraMatrix,newCameraMatrix):
    
    
    cm = newCameraMatrix #cameraMatrix
  
    dist = np.array([0,0,0,0,0])

   
    
    m = int( (k2_max - k2_min)/step)
    n = int( (k1_max - k1_min)/step)
    vec_k1 = np.zeros(n)
    vec_k2 = np.zeros(m)
    v_se = np.zeros((n,m))
    
    for i in range(0,n):
        #print(i)
        k1 = k1_min + i * step
        
        for j in range(0,m):
            
            k2 = k2_min + j * step
        
            vec_k1[i] = k1
            vec_k2[j] = k2
    
            dist = np.array([k1,k2,0,0,0])
            
        
            for df in list_df:
         
                vec_x, vec_y = undistortLine(df,cameraMatrix, dist, cm)
                slope, intercept, r, p, se = scipy.stats.linregress(vec_x,vec_y)
                v_se[i,j] = se + v_se[i,j] 
            

        
    return vec_k1, vec_k2, v_se


def find_minimum(vec_k1, vec_k2, v_se):
    
    #np.where( v_se == np.min(v_se) )
    
    ind = np.where( v_se == np.min(v_se) )[0][0]
    k1 = vec_k1[ind]
    
    ind = np.where( v_se == np.min(v_se) )[1][0]
    k2 = vec_k2[ind]
    
    print(k1,k2)
    return k1,k2


        
 
        






