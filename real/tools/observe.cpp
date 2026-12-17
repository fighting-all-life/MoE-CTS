// LowState only. No command publisher or mode switching.
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <iostream>
#include <thread>
#include <mutex>
#include <cmath>
#include <net/if.h>

int main(int argc, char** argv) {
    if (argc != 2 || !if_nametoindex(argv[1])) return 2;
    using State = unitree_go::msg::dds_::LowState_;
    using namespace unitree::robot;
    ChannelFactory::Instance()->Init(0, argv[1]);
    std::mutex mu;
    unsigned count=0, stale=0, invalid=0, last=0;
    State latest{};
    ChannelSubscriber<State> sub("rt/lowstate");
    sub.InitChannel([&](const void* p){
        std::lock_guard<std::mutex> guard(mu);
        latest = *static_cast<const State*>(p);
        if (count && latest.tick() <= last) ++stale;
        last = latest.tick();
        for (int j=0; j<12; ++j) {
            auto& m = latest.motor_state()[j];
            if (!std::isfinite(m.q()) || !std::isfinite(m.dq())) ++invalid;
        }
        for (auto x : latest.imu_state().quaternion()) if (!std::isfinite(x)) ++invalid;
        ++count;
    });
    unsigned prev=0, gaps=0;
    for (int i=0;i<10;++i) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        std::lock_guard<std::mutex> guard(mu);
        if (count==prev) ++gaps;
        std::cout << "samples/s=" << count-prev << " tick=" << last << " q:";
        if (count) for (int j=0;j<12;++j) std::cout << " " << latest.motor_state()[j].q();
        std::cout << std::endl;
        prev=count;
    }
    std::lock_guard<std::mutex> guard(mu);
    std::cout << "gaps=" << gaps << " nonmonotonic=" << stale << " invalid=" << invalid << std::endl;
    return (gaps || stale || invalid) ? 1 : 0;
}
