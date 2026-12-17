from course import *
import subprocess,os
from PIL import Image,ImageDraw,ImageFont
fontpath=os.getenv('CJK_FONT','/tmp/rss_zxm_fonts/usr/share/fonts/truetype/wqy/wqy-microhei.ttc')
sm,mid,big=[ImageFont.truetype(fontpath,i) for i in (19,23,31)]
a=np.load(out/'rollout.npz')
poses,z=a['poses'],a['metrics']
m=model()
m.vis.quality.offsamples=2
d=mj.MjData(m)
camera=mj.MjvCamera()
mj.mjv_defaultCamera(camera)
mint='#80f6cc'
dark=(9,24,36,230)
route2d=[(int(1070+8.2*x),int(182-8.2*y)) for x,y,_ in [route(s) for s in np.linspace(0,end,320)]]
def camera_frame(i,wide=False):
    d.qpos[:]=poses[i]
    mj.mj_forward(m,d)
    t,s,x,y,h,yaw,tilt,cmd,_,_,speed=z[i]
    angle=route(s)[2]
    if wide:
        camera.lookat[:]=[8,5,0]
        camera.distance=21.6
        camera.azimuth=90
        camera.elevation=-89.99
    else:
        camera.lookat[:]=z[max(0,i-10):i+11,2:5].mean(axis=0)+[.21*math.cos(angle),.21*math.sin(angle),-.03]
        camera.distance=2.18
        camera.azimuth=math.degrees(angle)+67
        camera.elevation=-24
    renderer.update_scene(d,camera=camera)
    pic=Image.fromarray(renderer.render())
    draw=ImageDraw.Draw(pic,'RGBA')
    def text(x,y,st,f=mid,col='white',anchor='lm'):
        draw.text((x,y),st,font=f,fill=col,anchor=anchor)
    draw.rectangle((0,0,1280,62),dark)
    draw.rectangle((0,660,1280,720),dark)
    text(1252,30,'Go2    /    MoE-CTS   31K    /    MuJoCo',mid,'white','rm')
    if wide:
        text(30,30,'混合地形    /    蛇形连续赛道',big,mint)
        text(30,689,'起点：左下    /    终点：右上      ·      10 种地形      ·      2 个回头弯      ·      路线 63.7 m',mid)
        for k,(st,name) in enumerate(sections):
            cx,cy,_=route([1.8,6.5,12.5,S+2,S+6,S+10,S+14,2*S+3,2*S+8.5,2*S+13.5][k])
            X,Y=640+(cx-8)*40.2,360-(cy-5)*40.2
            draw.rounded_rectangle((X-69,Y-17,X+69,Y+17),6,fill=dark)
            text(X,Y,f'{k+1:02d}  {name}',sm,mint,'mm')
        for s0 in [0,4,9,16,19.9,S,S+4,S+8,S+12,S+16,S+19.9,2*S,2*S+6,2*S+11,end]:
            x0,y0,theta=route(s0)
            X=640+(x0-8)*40.2
            Y=360-(y0-5)*40.2+32
            draw.polygon([(X+math.cos(theta+b)*10,Y-math.sin(theta+b)*10) for b in [0,2.35,-2.35]],fill='#fff0a3')
    else:
        k=max(j for j,(st,_) in enumerate(sections) if s>=st)
        label=f'{k+1:02d} / 10     {sections[k][1]}'
        if L<s<S or S+L<s<2*S: label='转弯    /    '+('第一弯' if s<S else '第二弯')
        if S+8<=s<S+16: label+='    ·    14 cm'
        text(30,30,label,big,mint)
        draw.rounded_rectangle((1020,77,1255,206),8,fill=dark)
        draw.line(route2d,fill='#6f828d',width=4)
        n=int(s/end*319)
        if n:draw.line(route2d[:n+1],fill=mint,width=4)
        px,py=route2d[n]
        draw.ellipse((px-6,py-6,px+6,py+6),fill='#ffca55')
        text(28,690,f'进度   {s:05.2f} / {end:.1f} m')
        text(360,690,f'前向速度   {np.mean(z[max(0,i-9):i+1,-1]):.2f} m/s')
        text(730,690,f'机身倾角   {tilt:.1f}°')
        text(1252,690,f'{t:.2f} s',mid,mint,'rm')
        draw.rectangle((0,655,int(1280*s/end),660),mint)
    return pic
with mj.Renderer(m,720,1280,max_geom=4000) as renderer:
    wide=camera_frame(0,True)
    wide.save(out/'overview.png')
    if '--preview' in sys.argv:
        sheet=Image.new('RGB',(960,1296))
        for j,i in enumerate([-1,82,325,592,980,1350,1760,1990,2220,2520,2830,3260]):
            pic=wide if i<0 else camera_frame(i)
            sheet.paste(pic.resize((480,270)),(480*(j%2),270*(j//2)))
        sheet.save(out/'preview.jpg',quality=92)
    else:
        cmd=[os.getenv('FFMPEG','ffmpeg'),'-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','25','-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-threads','4','-pix_fmt','yuv420p','-crf','17','-movflags','+faststart',str(out/'Go2_31K_serpentine.mp4')]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for i in range(100):proc.stdin.write(wide.tobytes())
            for i in range(0,len(z),2):
                proc.stdin.write(camera_frame(i).tobytes())
                if i%500==0:print('frame',i)
        assert proc.returncode==0
