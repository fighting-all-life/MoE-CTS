"""Render the four unperturbed 31k rollouts; run with MUJOCO_GL=egl."""
import os
import subprocess
import sys
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import torch
import mujoco as mj
from evaluate import OUT, models, load, trial, commands

root = OUT / 'eval_31500'
dest = root / 'Go2_31k_MuJoCo.mp4'
cases = [('forward','平地'), ('stairs','普通阶梯'), ('cross_slope','陡坡'), ('cross_stairs','高台阶')]
width, height = 1280, 720
font = os.getenv('CJK_FONT','/tmp/rss_zxm_fonts/usr/share/fonts/truetype/wqy/wqy-microhei.ttc')
small, big = [ImageFont.truetype(font,s) for s in (22,30)]
mint = '#73f4d1'

def frames(preview):
    policy = load(31000)
    traces = np.load(root/'traces.npz')
    for n,(case,title) in enumerate(cases,1):
        poses = []
        row,z = trial(policy,case,0.,poses=poses)
        np.testing.assert_allclose(z,traces[f'31000_{case}_0'],atol=1e-8,rtol=0)
        print(case,len(z),row[-4],flush=True)
        m = models['flat' if case=='forward' else case]
        d = mj.MjData(m)
        m.vis.global_.offwidth, m.vis.global_.offheight = width,height
        m.vis.quality.offsamples = 2
        cam = mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        cam.distance = 1.85 if n==1 else 2.5
        with mj.Renderer(m,height,width) as r:
            for i in (range(0,len(z),100) if preview else range(len(z))):
                d.qpos[:] = poses[i]
                mj.mj_forward(m,d)
                t,_,_,_,x,y,h,tilt = z[i]
                cam.lookat[:] = z[max(i-10,0):i+11,4:7].mean(axis=0)+[.18,0,-.02]
                cam.azimuth = 72 + 36*i/len(z)
                cam.elevation = -19 if n==1 else -23
                r.update_scene(d,camera=cam)
                frame = Image.fromarray(r.render())
                draw = ImageDraw.Draw(frame,'RGBA')
                draw.rectangle((0,0,width,70),(9,22,34,222))
                draw.text((32,34),f'0{n} / 04',font=small,fill=mint,anchor='lm')
                draw.text((148,34),title,font=big,fill='white',anchor='lm')
                draw.text((1248,34),'Go2    /    MoE-CTS    /    31k    /    MuJoCo',font=small,fill='white',anchor='rm')
                draw.rectangle((0,650,width,height),(9,22,34,226))
                speed = z[max(0,i-9):i+1,1].mean()
                for left,text in [(32,f'指令   {commands[case][0]:.2f} m/s'),
                                  (326,f'前向速度   {speed:.2f} m/s'),
                                  (692,f'前进距离   {x:.2f} m')]:
                    draw.text((left,685),text,font=small,fill='white',anchor='lm')
                draw.text((1248,685),f'{t:.2f} / {z[-1,0]:.0f} s',font=small,fill=mint,anchor='rm')
                draw.rectangle((0,646,int(width*t/z[-1,0]),650),mint)
                yield frame

if __name__ == '__main__':
    with torch.inference_mode():
        if '--preview' in sys.argv:
            sheet = Image.new('RGB',(3*384,7*216))
            for i,f in enumerate(frames(True)):
                sheet.paste(f.resize((384,216)),(i%3*384,i//3*216))
            sheet.save('/tmp/go2_31k_preview.jpg',quality=90)
        else:
            cmd = [os.getenv('FFMPEG','ffmpeg'),'-v','error','-y','-f','rawvideo',
                   '-pix_fmt','rgb24','-s','1280x720','-r','50','-i','pipe:0','-an',
                   '-c:v','libx264','-threads','4','-preset','veryfast','-crf','17',
                   '-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
            with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
                for f in frames(False):
                    proc.stdin.write(f.tobytes())
            if proc.returncode:
                raise SystemExit(proc.returncode)
