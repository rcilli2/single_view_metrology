import cv2
import numpy as np
import numpy.linalg as lin
import itertools
import matplotlib.pyplot as plt
import math
import os

"""
Vanishing point detection
"""

SIGMA = 0.1 # vanishing point score parameter (tolleranza su differenze di angoli espressi in radianti)

#v_detect

'''
Funzioni per rivelazione dei punti di fuga mediante linee prospettiche disegnate a mano
'''


def pts_to_line(x1,y1,x2,y2):
    '''
    endpoints coord to tuple of:
    line equation ax+by+c = 0 (a,b,c)
    center coord
    endpoint coord
    angle
    '''
    pt1 = np.array([x1, y1, 1])
    pt2 = np.array([x2, y2, 1])
    line = np.cross(pt1, pt2)
    # line = line / line[-1] 
    # line = normalize(line)
    # h_lines = np.append(h_lines, line.reshape((3, 1)), axis=1)
    center = (pt1 + pt2) / 2
    # centers = np.append(centers, center.reshape((3, 1)), axis=1)
    
    if line[1] != 0: angle = np.arctan(-line[0] / line[1])
    else: angle = (np.pi/2)
    
    return (line, center, (x1,y1,x2,y2), angle)
 

def vanish_pts(lines):
    # get all vanishing point candidates
    pairs = range(0,len(lines))
    idx = list(itertools.combinations(pairs,2))
    V = []
    for x in idx:
        i, j = x
        pt = np.cross(lines[i][0],lines[j][0])
        # if lin.norm(pt) < 5:
        # print(lines[i][2])
        # print(lines[j][2])
        # print(pt)
        # print('-----')
        if pt[-1] == 0: # indicate a infinite vanishing point
            a1, b1, c1 = lines[i][0]
            a2, b2, c2 = lines[j][0]
            normalize1 = np.sqrt(a1** 2 + b1 ** 2)
            normalize2 = np.sqrt(a2** 2 + b2 ** 2)
            co = 20000
            if b1 == 0: pt = np.array([-(c1 + c2)/2/a1 ,a1/normalize1 * co,1])
            else: 
                pt = np.array([-b1/normalize1 * co, a1/normalize1 * co - (c1/b1 + c2/b2)/2, 1])
                # print(lines[i][0])
                # print(lines[j][0])
                # print(c1/b1/normalize1)
                # print(pt)
            pt = pt.astype(int)
            V.append(pt)
        else:
            pt = pt/pt[-1]
            pt = pt.astype(int)
            # print(pt)
            V.append(pt)
    
    #vote/rank candidates
    votes = []
    for pt in V:
        score = 0
        for i in range(len(lines)):
            theta = lines[i][-1]
            v1 = np.array([lines[i][1][0] - pt[0], lines[i][1][1] - pt[1]])
            x1,y1,x2,y2 = lines[i][2]
            v2 = np.array([x2 - x1, y2 - y1])
            # print("here")
            if lin.norm(v1) == 0:
                val = 1
            else: val = v1.dot(v2) / lin.norm(v1) / lin.norm(v2)
            val = round(val, 6)
            # if abs(val) == 1 or val == 0: val = int(val)
            alpha = math.acos(val)
            # print(val)
            if alpha > np.pi/2: alpha = np.pi - alpha
            # print(pt, lines[i][2], alpha)
            score += lin.norm(v2) * np.exp(-abs(alpha) / 2 / SIGMA ** 2) 
        votes.append((pt,score))
    
    votes = sorted(votes, key=lambda tup: tup[-1], reverse=True)
    return votes

def process_lines(lines, merge = False):
    '''
    h_lines is the list of tuple (ax+by+c line coordinates, line center, line endpoints, line angle)
    '''
    h_lines = []
    # change line representations
    for i in lines:
        x1,y1,x2,y2 = i[0]
        h_lines.append(pts_to_line(x1,y1,x2,y2))

    # sort lines based on angle
    h_lines = sorted(h_lines, key=lambda tup: tup[-1], reverse=True)

    # merge similar lines
    if merge:
        print("Total detected line segments: ",len(h_lines))
        h_lines = merge_lines(h_lines)
        print("Merged line segments: ", len(h_lines))
    return h_lines


def merge_lines(lines, line_threshold=2, ang_threshold=5, gap_threshold=50):
    '''
    line_threshold: difference in c to merge two lines
    Ang_threshold: difference in angle (in degrees) between two lines
    '''
    # high precision clustering to weed out similar lines
    ret = []
    assigned = set()
    for i in range(len(lines)):
        if i in assigned: continue
        line1 = lines[i]
        temp = [line1]
        for j in range(i+1, len(lines)):
            line2 = lines[j]
            if abs(line1[-1] - line2[-1]) < ang_threshold/180*np.pi or \
               abs(line1[-1] - line2[-1]) > np.pi - ang_threshold/180*np.pi:
                x1, y1, x2, y2 = line2[2]
                dist1 = pt_to_line_dist(line1[0],(x1,y1)) 
                dist2 = pt_to_line_dist(line1[0],(x2,y2))
                if dist1 <= line_threshold and dist2 <= line_threshold:
                    if i not in assigned: 
                        temp = [i,j]
                        assigned.add(i)
                        assigned.add(j)
                    else:
                        temp.append(j)
                        assigned.add(j)
        if i not in assigned:
            temp = [i]

        idx = [lines[k][2] for k in temp]
        idx = sorted(idx, key=lambda tup: tup[0], reverse=False)
        curr = idx[0]
        done = False
        for k in range(1,len(idx)):
            x1, y1, x2, y2 = curr
            x3, y3, x4, y4 = idx[k]
            if x2 >= x3 or lin.norm([x3-x2, y3-y2]) <= gap_threshold:
                curr = (x1, y1, x4, y4)
                done = False
            else: 
                ret.append(pts_to_line(*curr))
                curr = x3, y3, x4, y4
                done = True
        if not done: ret.append(pts_to_line(*curr))

    ret = sorted(ret, key=lambda tup: tup[-1], reverse=True)
    return ret




def read_lines_from_csv(input_file):
    
    lx = np.loadtxt(input_file, delimiter=",")
    list_x = np.zeros((lx.shape[0],1,lx.shape[1]))
    
    for i in range(0,len(lx)):
        list_x[i,0,:] = lx[i]
    
    return list_x


def find_vanishing(lines_x,lines_y,lines_z):
    
    #funzione alimentata con lista di vettori corrispondenti alle linee tracciate dall'operatore nelle direzioni XYZ
    
    lines_x = process_lines(lines_x, merge = False)
    lines_y = process_lines(lines_y, merge = False)
    lines_z = process_lines(lines_z, merge = False)
    
    #search for 3 orthogonal vanish points
    votes_x = vanish_pts(lines_x)
    votes_y = vanish_pts(lines_y)
    votes_z = vanish_pts(lines_z)
        
    v1 = votes_x[0]
    v2 = votes_y[0]
    v3 = votes_z[0]
    
    print(v1[0])
    print(v2[0])
    print(v3[0])
    
    V = [v1[0],v2[0],v3[0]]
    
    return V


def draw_XYZ(img,lines_x,lines_y,lines_z,filename):
    
    #img1 = img
    
    for line in lines_x:
        x1 = int(line[0][0])
        y1 = int(line[0][1])
        x2 = int(line[0][2])
        y2 = int(line[0][3])
        
        cv2.line(img,(x1,y1),(x2,y2),(255,0,0),2)
        
    for line in lines_y:
        x1 = int(line[0][0])
        y1 = int(line[0][1])
        x2 = int(line[0][2])
        y2 = int(line[0][3])
        
        cv2.line(img,(x1,y1),(x2,y2),(255,255,0),2)

    for line in lines_z:
        x1 = int(line[0][0])
        y1 = int(line[0][1])
        x2 = int(line[0][2])
        y2 = int(line[0][3])
        
        cv2.line(img,(x1,y1),(x2,y2),(0,255,0),2)
            
    
    OUTPUT_DIR = "output/"
    
    cv2.imwrite(OUTPUT_DIR + "lines_ext_" + os.path.basename(filename) , img)
    
    return 

    
def draw_vp(img,V,cross_v, filename):
    
    h, w, c = img.shape
    color = (255,255,0)
    radius = 10
    thickness = 10 
    
    
    top = -np.minimum(0,V[2][1])
    bottom = np.maximum(0,V[2][1]-h)
    left = -np.minimum(0,V[0][0])
    right = np.maximum(0,V[1][0]-w)
    
    print(top)
    print(bottom)
    print(left)
    print(right)
    
    ext_img = cv2.copyMakeBorder(img,top,bottom,left,right,borderType = cv2.BORDER_CONSTANT)

    for i in range(0,3):
        center = tuple(V[i]) [0:2] #(511, 459)
        center = (round(center[0])+left,round(center[1])+top)
        center = center
        ext_img = cv2.circle(ext_img, center, radius, color,thickness)
        print(center)
    
    color = (255,0,0)
    center = (round(center[0])+left,round(center[1])+bottom)
    ext_img = cv2.circle(ext_img, center, radius, color,thickness)
    
    OUTPUT_DIR = "output/"
    
    cv2.imwrite(OUTPUT_DIR + "vp_ext_" + os.path.basename(filename) , ext_img)
       
    return 


