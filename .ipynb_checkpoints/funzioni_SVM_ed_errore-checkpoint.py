import cv2
import numpy as np
import vanishing_point_manual as vp

def read_lines_from_csv_bootstrapping(input_file,error = 1):
    
    lx = np.loadtxt(input_file, delimiter=",")
    list_x = np.zeros((lx.shape[0],1,lx.shape[1]))
    
    for i in range(0,len(lx)):
        list_x[i,0,:] = lx[i] + np.array([np.random.randint(low = -1, high = 1),
                                          np.random.randint(low = -1, high = 1),
                                          np.random.randint(low = -1, high = 1),
                                          np.random.randint(low = -1, high = 1)])
    
    return list_x

  

def cross_ratio(V,r,b,t0,b0): #path_ref,path_obj):
    
    #r = np.loadtxt(path_ref, delimiter=",")[0] #np.array([742,1258,1]) 
    #b = np.loadtxt(path_ref, delimiter=",")[1] #np.array([731,1515,1]) 

    #t0 = np.loadtxt(path_obj, delimiter=",")[0] #np.array([268,344,1]) 
    #b0 = np.loadtxt(path_obj, delimiter=",")[1] #np.array([288,896,1]) 

    
    cross_b = np.cross(b,b0)
    cross_b = cross_b/cross_b[2]
    cross_v = np.cross(V[0],V[1])
    cross_v = np.cross(cross_b,cross_v)
    cross_v = cross_v/cross_v[2]

    t = np.cross( np.cross(cross_v,t0) , np.cross(r,b))
    t = t/t[2]

    dist_tb = np.linalg.norm(t-b)
    dist_rb = np.linalg.norm(r-b)

    cr = (dist_tb/dist_rb)*(np.linalg.norm(V[2]-r)/np.linalg.norm(V[2]-t))
    print(cr)
    
    return cross_v,cr


def height_estimation(cr,R):
    #cr e' il cross-ratio
    #R e' l'altezza di riferimento
    
    H = cr*R
    return H



import scipy.stats

def mean_confidence_interval(data, confidence=0.95):
    a = 1.0 * np.array(data)
    n = len(a)
    m, se = np.mean(a), scipy.stats.sem(a)
    h = se * scipy.stats.t.ppf((1 + confidence) / 2., n-1)
    return m, m-h, m+h
    


def single_view_metrology(lines_x,lines_y,lines_z,R,r,b,t0,b0):
    
    '''
    lines_x, lines_y, lines_z sono liste di array 1-d a quattro componenti (x0,y0,x1,y1) con (x0,y0) e (x1,y1) estremi dei segmenti espressi in pixel
    
    R (float) = altezza oggetto di riferimento (in metri o cm)
    
    r,b sono top (r) e bottom (b) dell'oggetto di riferimento (in pixel)
    t0, b0 sono top (t0) e bottom (b0) dell'oggetto in pixel
    
    
    '''
    
    V = vp.find_vanishing(lines_x,lines_y,lines_z)
    cross_v,cr = cross_ratio(V,r,b,t0,b0)
    H = height_estimation(cr,R)
    
    return H
    
    
