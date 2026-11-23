from pathlib import Path
import tempfile
from types import SimpleNamespace
import cv2
import numpy as np
import scrollverse_cli as s

temporary=tempfile.TemporaryDirectory(prefix='scrollverse-test-')
root=Path(temporary.name)
root.mkdir(exist_ok=True)
master=root/'source.png'
h,w=360,1800
im=np.zeros((h,w,3),np.uint8)
im[:,:,0]=np.arange(w,dtype=np.uint16)[None,:]%180+40
im[:,:,1]=145
im[:,:,2]=np.arange(h,dtype=np.uint16)[:,None]%100+100
for x in range(100,w,200):cv2.circle(im,(x,180),30,(30,70,220),-1)
s.write_image(master,im)
job=root/'job'
s.prepare(SimpleNamespace(out=str(job),master=str(master),seconds=4,protect=[],images=None,allow_approx=False))
p=s.load_plan(job)
for tile in p['slices']:
    reference=cv2.resize(s.read_image(job/tile['image']),(640,360))
    writer=cv2.VideoWriter(str(job/tile['video']),cv2.VideoWriter_fourcc(*'mp4v'),12,(640,360))
    assert writer.isOpened()
    for f in range(tile['duration']*12):
        frame=reference.copy()
        cv2.circle(frame,(320+int(12*np.sin(f/8)),180),8,(0,255,255),-1)
        writer.write(frame)
    writer.release()
s.render(SimpleNamespace(job=str(job),output=None,fps=24))
cap=cv2.VideoCapture(str(job/'scroll_16x9.mp4'))
assert cap.isOpened()
assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))==1280
assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))==720
assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==96
frames=[]
while True:
    ok,frame=cap.read()
    if not ok:break
    frames.append(frame)
assert len(frames)==96
assert np.mean(np.abs(frames[20].astype(float)-frames[70].astype(float)))>5
cap.release()
# Incorrect short video must fail before writing a finished result.
spec=dict(p['slices'][0],exposure=100)
try:s.Clip(job/p['slices'][0]['video'],spec)
except ValueError:pass
else:raise AssertionError('short clip was accepted')
print('PASS: prepare -> synthetic moving clips -> spatial render -> decode 96 frames, 1280x720 MP4; short clip rejected')

temporary.cleanup()

