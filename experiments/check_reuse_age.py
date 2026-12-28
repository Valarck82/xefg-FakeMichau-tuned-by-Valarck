"""Run from the repository root with Python 3 and a C++23 compiler.
The real Reuse and ReuseAge, without a game: how often the U-Net's deep layers run in full at each frame rate.
"""
from pathlib import Path
import subprocess as sp
import tempfile
s=Path('src/NetworkPort.cpp').read_text()
def part(a,b):
    i=s.index(a)
    return s[i:s.index(b,i)]
cpp=r'''
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <random>
#include <utility>
#include "ReuseAge.h"
namespace Log { template<class... A> void Info(const char*,A&&...){} }
namespace Plugin { struct { std::atomic<float> reuseMotion=0.01f; std::atomic_bool reuseStagger=false; std::atomic<int32_t> deepReuse=6; } options; }
''' + part('	struct CameraMotion','	// How far the rotation per frame') + '''
float ReuseMotionLimit(){return Plugin::options.reuseMotion;}
std::atomic_uint64_t pairTick=0;
std::atomic<uint32_t> deepMost=ReuseAge::Most;
''' + part('	struct Reuse\n','	// DLSSG_TO_XEFG_DEEP_REUSE: keep the output') + r'''
struct Out { double full, oldest; unsigned steps, changes; };
Out run(double fps,int n,bool stagger,double limit,double jitter)
{
	Plugin::options.deepReuse=n; Plugin::options.reuseStagger=stagger; pairTick=0; deepMost=ReuseAge::Most;
	ReuseAge age; Reuse reuse{"",&Plugin::options.deepReuse,2,&deepMost};
	std::mt19937 rng(1); std::uniform_real_distribution<double> noise(-jitter,jitter);
	double now=1000,made=0,oldest=0; unsigned full=0,changes=0,before=0,count=0;
	for(int i=0;i<4000;i++){
		now+=1000/fps*(1+noise(rng));
		pairTick++; age.Frame(now,limit); deepMost=age.steps;
		const bool reused=reuse.Due(7);
		if(!reused) made=now;
		if(i<100){before=age.steps;continue;}
		changes+=before!=age.steps; before=age.steps; count++; full+=!reused; oldest=std::max(oldest,now-made);
	}
	return {double(full)/count,oldest,age.steps,changes};
}
int main()
{
	std::puts(" fps  N  full runs: before -> now   oldest ms: before -> now");
	for(bool stagger:{false,true}) for(double fps:{24.,30.,40.,58.,80.,120.,144.,165.,240.}) for(int n:{2,3,6}){
		const Out was=run(fps,n,stagger,0,0),is=run(fps,n,stagger,35,0),shaky=run(fps,n,stagger,35,.3);
		if(!stagger) std::printf("%4.0f  %d  1 of %.2f -> 1 of %.2f   %5.0f -> %4.0f\n",fps,n,1/was.full,1/is.full,was.oldest,is.oldest);
		assert(std::abs(1/was.full-n)<.02);
		// As set where that isn't too old, and the 1 of 2 always
		if((n-1)*1000/fps<=35/1.1||n==2) assert(is.full==was.full);
		assert(is.oldest<=std::max(35.,1000/fps)+.01);
		assert(is.full<=.5+.001&&is.changes==0&&shaky.changes<=4);
	}
	// A pause isn't a frame rate, and the rate is followed both ways
	ReuseAge a; double t=0;
	for(int i=0;i<500;i++)a.Frame(t+=1000/144.,35);
	assert(a.steps==6);
	a.Frame(t+=5000,35); assert(a.steps==6);
	for(int i=0;i<500;i++)a.Frame(t+=1000/58.,35);
	assert(a.steps==3);
	for(int i=0;i<500;i++)a.Frame(t+=1000/160.,35);
	assert(a.steps==6);
	a.Frame(t+=6,0); assert(a.steps==6);
	std::puts("PASS 54 cases, staggered and not, with and without uneven frame times.");
}
'''
with tempfile.TemporaryDirectory() as d:
    p=Path(d,'t.cpp'); p.write_text(cpp)
    sp.run(['g++','-std=c++23','-O1','-Wall','-Isrc',str(p),'-o',d+'/t'],check=True)
    sp.run([d+'/t'],check=True)
