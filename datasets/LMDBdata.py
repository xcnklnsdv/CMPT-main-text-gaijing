import cv2
import lmdb
import numpy as np
 
env = lmdb.open('/home/NAS/Videodataset/CKinetics/kinetics400_train_compressed_frames.lmdb')
 
txn = env.begin()
 
for key, value in txn.cursor(): #遍历 
  print(key)
  print(value)
 
env.close()