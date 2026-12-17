#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/idl/go2/LowCmd_.hpp>
#include <onnxruntime_c_api.h>
#include <mujoco/mujoco.h>
#include <nlohmann/json.hpp>
#include <condition_variable>
#include <fstream>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <thread>
#include <unistd.h>
using namespace unitree::robot;
using namespace std::chrono_literals;
using State = unitree_go::msg::dds_::LowState_;
using Cmd = unitree_go::msg::dds_::LowCmd_;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

template<class T> struct Inbox {
    std::mutex lock;
    std::condition_variable ready;
    T msg{};
    ChannelSubscriber<T> sub;
    Inbox(std::string topic):sub(topic) {
        sub.InitChannel([this](const void* p){
            std::lock_guard<std::mutex> guard(lock);
            msg = *static_cast<const T*>(p);
            ready.notify_one();
        });
    }
    template<class Pred> bool get(T& out, Pred pred, std::chrono::milliseconds timeout){
        std::unique_lock<std::mutex> guard(lock);
        if(!ready.wait_for(guard,timeout,[&]{return pred(msg);})) return false;
        out=msg;
        return true;
    }
};

struct Policy {
    const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    OrtEnv* env{};
    OrtSessionOptions* options{};
    OrtSession* session{};
    OrtMemoryInfo* mem{};
    OrtValue *input{}, *output{};
    float hist[450]{}, act[12]{};
    void check(OrtStatus* status){
        if(status) throw std::runtime_error(api->GetErrorMessage(status));
    }
    Policy(const std::string& path){
        check(api->CreateEnv(ORT_LOGGING_LEVEL_ERROR,"go2",&env));
        check(api->CreateSessionOptions(&options));
        check(api->SetIntraOpNumThreads(options,1));
        check(api->CreateSession(env,path.c_str(),options,&session));
        check(api->CreateCpuMemoryInfo(OrtArenaAllocator,OrtMemTypeDefault,&mem));
        int64_t in[]={1,450}, out[]={1,12};
        check(api->CreateTensorWithDataAsOrtValue(mem,hist,sizeof hist,in,2,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&input));
        check(api->CreateTensorWithDataAsOrtValue(mem,act,sizeof act,out,2,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&output));
    }
    void step(float* frame){
        int start=0;
        for(int width:{3,3,3,12,12,12}){
            auto term=hist+10*start;
            std::memmove(term,term+width,9*width*sizeof(float));
            std::copy_n(frame+start,width,term+9*width);
            start+=width;
        }
        const char *x="obs", *y="actions";
        const OrtValue* feeds[]={input};
        check(api->Run(session,nullptr,&x,feeds,1,&y,1,&output));
        for(float v:act) if(!std::isfinite(v)) throw std::runtime_error("invalid action");
    }
    ~Policy(){
        api->ReleaseValue(input); api->ReleaseValue(output);
        api->ReleaseMemoryInfo(mem); api->ReleaseSession(session);
        api->ReleaseSessionOptions(options); api->ReleaseEnv(env);
    }
};

int controller(const Json& cfg, std::string base){
    Policy net(cfg.at("model").get<std::string>());
    ChannelPublisher<Cmd> tx(base+"cmd");
    tx.InitChannel();
    Inbox<State> rx(base+"state");
    auto map=cfg.at("joint_ids_map").get<std::array<int,12>>();
    auto scale=cfg.at("scales").get<std::array<float,45>>();
    auto& action=cfg.at("actions").at("JointPositionAction");
    std::ofstream replay("policy.bin",std::ios::binary);
    Cmd cmd{};
    unsigned n=cfg.at("steps");
    for(unsigned k=1;k<=n;){
        State state;
        if(!rx.get(state,[&](auto& s){return s.tick()>=k;},k==1?8000ms:1500ms))
            throw std::runtime_error("no new LowState");
        if(state.tick()!=k) throw std::runtime_error("skipped state");
        if(k==11 && cfg.at("fault").get<bool>()) return 0;
        auto& imu=state.imu_state();
        auto [w,x,y,z]=imu.quaternion();
        float f[45]{};
        std::copy_n(imu.gyroscope().begin(),3,f);
        f[3]=2*(w*y-z*x); f[4]=-2*(z*y+w*x); f[5]=1-2*(w*w+z*z);
        f[6]=1;
        for(int i=0;i<12;i++){
            auto& j=state.motor_state()[map[i]];
            f[9+i]=j.q()-cfg.at("default_joint_pos")[i].get<float>();
            f[21+i]=j.dq();
            f[33+i]=net.act[i];
        }
        for(int i=0;i<45;i++) f[i]*=scale[i];
        net.step(f);
        replay.write((char*)net.hist,sizeof net.hist);
        replay.write((char*)net.act,sizeof net.act);
        for(int i=0;i<12;i++){
            auto& m=cmd.motor_cmd()[map[i]];
            m.mode()=1;
            m.kp()=cfg.at("stiffness")[i];
            m.kd()=cfg.at("damping")[i];
            auto& limits=action.at("clip")[i];
            net.act[i]=std::clamp(net.act[i],limits[0].get<float>(),limits[1].get<float>());
            m.q()=action.at("offset")[i].get<float>()+net.act[i]*action.at("scale")[i].get<float>();
        }
        cmd.reserve()=k;
        // Discovery can be asymmetric. Resend frame 1 without updating history.
        tx.Write(cmd);
        if(k==1){
            for(int r=0;r<200 && !rx.get(state,[](auto& s){return s.tick()>1;},20ms);r++) tx.Write(cmd);
        }
        ++k;
    }
    std::this_thread::sleep_for(100ms);
    return 0;
}

int simulate(const Json& cfg,std::string base){
    char error[1024]{};
    auto m=std::unique_ptr<mjModel,decltype(&mj_deleteModel)>(
        mj_loadXML(cfg.at("xml").get<std::string>().c_str(),nullptr,error,sizeof error),mj_deleteModel);
    if(!m) throw std::runtime_error(error);
    auto& sc=cfg.at("scene");
    m->opt.timestep=sc.at("simulation_dt");
    m->opt.integrator=mjINT_IMPLICITFAST;
    m->opt.solver=mjSOL_NEWTON;
    m->opt.iterations=sc.at("solver_iterations");
    m->opt.ls_iterations=sc.at("line_search_iterations");
    auto d=std::unique_ptr<mjData,decltype(&mj_deleteData)>(mj_makeData(m.get()),mj_deleteData);
    // Independent simulator mapping: SDK motor order FR FL RR RL.
    int q[12],v[12],a[12];
    Cmd cmd{};
    for(int i=0;i<12;i++){
        int p=(i/3^1)*3+i%3;
        auto name=sc.at("policy_joint_names")[p].get<std::string>();
        int j=mj_name2id(m.get(),mjOBJ_JOINT,name.c_str());
        if(j<0) throw std::runtime_error(name);
        q[i]=m->jnt_qposadr[j]; v[i]=m->jnt_dofadr[j];
        a[i]=-1;
        for(int t=0;t<m->nu;t++) if(m->actuator_trnid[2*t]==j) a[i]=t;
        if(a[i]<0) throw std::runtime_error("missing actuator");
        auto& mc=cmd.motor_cmd()[i];
        mc.q()=sc.at("default_angles")[p]; mc.kp()=sc.at("kps")[p]; mc.kd()=sc.at("kds")[p];
    }
    mj_forward(m.get(),d.get());
    ChannelPublisher<State> tx(base+"state");
    tx.InitChannel();
    Inbox<Cmd> rx(base+"cmd");
    State state{};
    auto& motor=sc.at("motor");
    double x1=motor.at("X1"),x2=motor.at("X2"),y1=motor.at("Y1"),y2=motor.at("Y2");
    std::ofstream log("trace.csv");
    log<<"tick,time,x,y,z,tilt_deg,rtt_ms\n";
    unsigned n=cfg.at("steps");
    double maxTilt=0;
    for(unsigned k=1;k<=n;k++){
        for(int sub=0;sub<4;sub++){
            for(int i=0;i<12;i++){
                auto& c=cmd.motor_cmd()[i];
                double speed=d->qvel[v[i]];
                double tau=c.kp()*(c.q()-d->qpos[q[i]])-c.kd()*speed;
                double cap=(tau*speed>0?y1:y2)*std::clamp((x2-std::abs(speed))/(x2-x1),0.,1.);
                if(!std::isfinite(tau)) throw std::runtime_error("bad torque");
                d->ctrl[a[i]]=std::clamp(tau,-cap,cap);
            }
            mj_step(m.get(),d.get());
        }
        state.tick()=k;
        std::copy_n(d->qpos+3,4,state.imu_state().quaternion().begin());
        std::copy_n(d->qvel+3,3,state.imu_state().gyroscope().begin());
        for(int i=0;i<12;i++){
            state.motor_state()[i].q()=d->qpos[q[i]];
            state.motor_state()[i].dq()=d->qvel[v[i]];
        }
        auto start=Clock::now();
        do{
            tx.Write(state);
            if(rx.get(cmd,[&](auto& c){return c.reserve()==k;},k==1?20ms:500ms)) break;
            if(k>1 || Clock::now()-start>8s){
                std::cerr<<"LowCmd timeout: stopped at tick "<<k<<std::endl;
                return k==11?3:2;
            }
        }while(true);
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        auto pos=d->qpos;
        double tilt=std::acos(std::clamp(1-2*(pos[4]*pos[4]+pos[5]*pos[5]),-1.,1.))*180/M_PI;
        maxTilt=std::max(maxTilt,tilt);
        log<<k<<','<<d->time<<','<<pos[0]<<','<<pos[1]<<','<<pos[2]<<','<<tilt<<','<<ms<<'\n';
    }
    std::cout<<"frames="<<n<<" time="<<d->time<<" x="<<d->qpos[0]<<" maxTilt="<<maxTilt<<std::endl;
    return 0;
}

int main(int argc,char** argv) try {
    Json cfg=Json::parse(std::cin);
    if(argc!=2) return 1;
    unsetenv("CYCLONEDDS_URI");
    ChannelFactory::Instance()->Init(87,"lo");
    std::cout<<argv[1]<<" pid="<<getpid()<<" domain=87 interface=lo"<<std::endl;
    std::string base="rss_sim_"+cfg.at("token").get<std::string>()+"_";
    return std::string(argv[1])=="controller"?controller(cfg,base):simulate(cfg,base);
} catch(const std::exception& e){
    std::cerr<<e.what()<<std::endl;
    return 1;
}
