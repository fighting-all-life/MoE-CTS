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
def camera_frame(i,wide=False):
    d.qpos[:]=poses[i]
    mj.mj_forward(m,d)
    t,s,x,y,h,yaw,tilt,cmd,_,_,speed=z[i]
    angle=route(s)[2]
    if wide:
        camera.lookat[:]=[mirror/2,0,1.25]
        camera.distance=10.6
        camera.azimuth=90
        camera.elevation=-13
    else:
        camera.lookat[:]=z[max(0,i-10):i+11,2:5].mean(axis=0)+[.21*math.cos(angle),.21*math.sin(angle),-.03]
        camera.distance=2.45
        camera.azimuth=math.degrees(angle)+73+34*x/end
        camera.elevation=-16
    renderer.update_scene(d,camera=camera)
    pic=Image.fromarray(renderer.render())
    draw=ImageDraw.Draw(pic,'RGBA')
    def text(x,y,st,f=mid,col='white',anchor='lm'):
        draw.text((x,y),st,font=f,fill=col,anchor=anchor)
    draw.rectangle((0,0,1280,62),dark)
    draw.rectangle((0,660,1280,720),dark)
    text(1252,30,'Go2    /    MoE-CTS   31K    /    MuJoCo',mid,'white','rm')
    if wide:
        text(30,30,'15 级楼梯   /   连续上下行',big,mint)
        text(30,690,'级高 15 至 18 cm       踏深 30 至 28 cm       累计爬升 2.475 m       平台长 1.8 m',mid)
    else:
        pos=min(x,mirror-x)
        k=np.searchsorted(edges,pos,side='right')-1
        if 0<=k<15:
            up=x<mirror/2
            label=('上楼   ' if up else '下楼   ')+f'{k+1 if up else 15-k:02d} / 15'
            text(294,31,f'级高 {100*rise[k]:.1f} cm     踏深 {100*depth[k]:.1f} cm',mid)
        else:
            label=('接近楼梯' if x<start else '回到平地') if k<0 else '顶部平台'
        text(30,30,label,big,mint)
        text(28,690,f'前进距离   {max(0,x):.2f} m')
        text(360,690,f'前向速度   {np.mean(z[max(0,i-9):i+1,-1]):.2f} m/s')
        text(730,690,f'机身倾角   {tilt:.1f}°')
        text(1252,690,f'{t:.2f} s',mid,mint,'rm')
        draw.rectangle((0,655,int(1280*s/end),660),mint)
    return pic
with mj.Renderer(m,720,1280,max_geom=4000) as renderer:
    wide=camera_frame(0,True)
    wide.save(out/'overview.png')
    if '--preview' in sys.argv:
        sheet=Image.new('RGB',(960,810))
        for j,i in enumerate([-1,135,269,428,560,690]):
            pic=wide if i<0 else camera_frame(i)
            sheet.paste(pic.resize((480,270)),(480*(j%2),270*(j//2)))
        sheet.save(out/'preview.jpg',quality=92)
    else:
        cmd=[os.getenv('FFMPEG','ffmpeg'),'-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','50','-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-threads','4','-pix_fmt','yuv420p','-crf','17','-movflags','+faststart',str(out/'Go2_31K_stairs15.mp4')]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for i in range(150):proc.stdin.write(wide.tobytes())
            for i in range(len(z)):
                proc.stdin.write(camera_frame(i).tobytes())
                if i%500==0:print('frame',i)
        assert proc.returncode==0

