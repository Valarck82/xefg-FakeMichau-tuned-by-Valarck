// XeFG's 2x2 splat (worked out on the CPU from TunedSplat.comp's own words) and FakeMichau's map, against the splat by columns and the map for it
// From the repository root, on Mesa's software Vulkan (dxil-spirv is third_party/dxil-spirv's CLI):
//   dxil-spirv XeFGMotionMapInverted.dxil --ssbo-srv --ssbo-uav --output own.spv, the same for XeFGMotionMapColumns.dxil into columns.spv
//   glslang -V --target-env vulkan1.3 -o splat.spv src/shaders/tuned/TunedSplat.comp
//   g++ -std=c++20 -O2 experiments/michau-columns/check.cpp -o check -lvulkan
//   SOFTWARE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json ./check splat.spv own.spv columns.spv
#define MEMORY_MODEL
#include "../aco-win-rdna2/vk.hpp"
#include <memory>
V load(const char*p){ifstream f(p,ios::binary);string s((istreambuf_iterator<char>(f)),{});V v(s.size()/4);memcpy(v.data(),s.data(),v.size()*4);return v;}
struct Pipe{VkPipeline p;VkPipelineLayout l;VkDescriptorSetLayout s;V b;vector<VkDescriptorType> t;};
Pipe make(V code,vector<pair<U,VkDescriptorType>> bind,U push){
 Pipe r;vector<VkDescriptorSetLayoutBinding> e;for(auto[b,t]:bind){e.push_back({b,t,1,CS});r.b.push_back(b);r.t.push_back(t);}
 VkDescriptorSetLayoutCreateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};si.bindingCount=e.size();si.pBindings=e.data();check(vkCreateDescriptorSetLayout(dev,&si,nullptr,&r.s));setlayouts.push_back(r.s);
 VkPushConstantRange pc{CS,0,push};VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};li.setLayoutCount=1;li.pSetLayouts=&r.s;if(push)li.pushConstantRangeCount=1,li.pPushConstantRanges=&pc;
 check(vkCreatePipelineLayout(dev,&li,nullptr,&r.l));layouts.push_back(r.l);
 VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};mi.codeSize=code.size()*4;mi.pCode=code.data();VkShaderModule m;check(vkCreateShaderModule(dev,&mi,nullptr,&m));
 VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,nullptr,0,CS,m,"main"};ci.layout=r.l;
 check(vkCreateComputePipelines(dev,nullptr,1,&ci,nullptr,&r.p));pipes.push_back(r.p);vkDestroyShaderModule(dev,m,nullptr);return r;}
struct Arg{VkBuffer b=nullptr;VkImageView v=nullptr;VkDeviceSize size=VK_WHOLE_SIZE;};
void run(Pipe&p,vector<Arg> a,const void*pc,U n,U x,U y){
 VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,nullptr,desc,1,&p.s};VkDescriptorSet s;check(vkAllocateDescriptorSets(dev,&ai,&s));
 for(U i=0;i<a.size();i++){VkDescriptorBufferInfo b{a[i].b,0,a[i].size};VkDescriptorImageInfo im{nullptr,a[i].v,GEN};VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,nullptr,s,p.b[i],0,1,p.t[i]};(a[i].v?(void*&)w.pImageInfo:(void*&)w.pBufferInfo)=a[i].v?(void*)&im:(void*)&b;vkUpdateDescriptorSets(dev,1,&w,0,nullptr);}
 vkCmdBindPipeline(cmd,CP,p.p);vkCmdBindDescriptorSets(cmd,CP,p.l,0,1,&s,0,nullptr);if(n)vkCmdPushConstants(cmd,p.l,CS,0,n,pc);vkCmdDispatch(cmd,x,y,1);barrier(true);}
int main(int c,char**a){
 init();const auto SI=VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,SB=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,UB=VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
 Pipe splat=make(load(a[1]),{{0,SI},{1,SI},{2,SB}},40),own=make(load(a[2]),{{4,SI},{5,SI},{8,SB},{0,SB},{6,UB}},0),col=make(load(a[3]),{{4,SI},{5,SI},{8,SB},{0,SB},{6,UB}},0);
 U bad=0,total=0;U sizes[][2]={{960,540},{853,480},{37,23},{16,16},{1,1},{640,361}};
 for(auto [W,H]:sizes)for(U seed=0;seed<5;seed++){
  mt19937 g(seed*77+W);auto f=[&](float lo,float hi){return uniform_real_distribution<float>(lo,hi)(g);};
  begin();Img mv(W,H,VK_FORMAT_R32G32_SFLOAT,8,false),dp(W,H,VK_FORMAT_R32_SFLOAT,4,false);
  U mapBytes=(W+2)*(H+2)*16,colBytes=(W+1)*H*8;
  Buf up(W*H*12,true),colSplat(colBytes+64),x2(W*H*8+16,true),x1(colBytes+64,true),m0(mapBytes),m1(mapBytes),out(mapBytes*2,true),cb(256,true);
  float*q=(float*)up.ptr;float amp[]={0,3,40,8,300};
  for(U y=0;y<H;y++)for(U x=0;x<W;x++){bool front=(x/40+y/30)%3==0;float A=amp[seed];
   q[2*(y*W+x)]=seed==3?(front?5.3f:-2.6f)+f(-.6f,.6f):f(-A,A);q[2*(y*W+x)+1]=seed==3?(front?-3.2f:1.1f)+f(-.6f,.6f):f(-A,A);
   if(seed==2&&g()%97==0)q[2*(y*W+x)]=INFINITY;q[2*W*H+y*W+x]=seed==3?(front?.4f:.02f)+f(0,.01f):seed==0?.5f:f(0,1);}
  auto r0=mv.region(),r1=dp.region(W*H*8);vkCmdCopyBufferToImage(cmd,up.b,mv.im,GEN,1,&r0);vkCmdCopyBufferToImage(cmd,up.b,dp.im,GEN,1,&r1);
  vkCmdFillBuffer(cmd,colSplat.b,0,VK_WHOLE_SIZE,0);vkCmdFillBuffer(cmd,m0.b,0,VK_WHOLE_SIZE,0x12345678);vkCmdFillBuffer(cmd,m1.b,0,VK_WHOLE_SIZE,0x12345678);barrier(true);
  float s=.5f;struct{U in[2],out[2];float sc[2];int b[4];} pc{{W,H},{W,H},{s,s},{}};
  run(splat,{{nullptr,mv.v},{nullptr,dp.v},{colSplat.b,nullptr,colBytes}},&pc,40,(W+15)/16,(H+7)/8);
  VkBufferCopy cp{0,0,colBytes};vkCmdCopyBuffer(cmd,colSplat.b,x1.b,1,&cp);submit();
  // XeFG's: every vector in its 2 x 2 cells, on the CPU
  memset(x2.ptr,0,W*H*8);
  auto half=[](float v){U a=bit_cast<U>(v)+4096,e=a>>23&255,m=a&0x7fffff,h=e>112?((a>>13)+16384)&32767:e>=102?(((m+8384512)>>((125-e)&31))+1)>>1:0;return (a>>16&32768)|(e>143?32767:h);};
  for(int y=0;y<int(H);y++)for(int x=0;x<int(W);x++){float vx=q[2*(y*W+x)]*s,vy=q[2*(y*W+x)+1]*s;if(!isfinite(vx)||!isfinite(vy))continue;
   int tx=x+int(floorf(vx+.5f)),ty=y+int(floorf(vy+.5f));float d=1.f-(1.f-q[2*W*H+y*W+x]);U k=0x80000000u|min(U(d*32767.f),32767u)<<16;
   for(int j=0;j<4;j++){int cx=tx+j%2,cy=ty+j/2;if(cx<0||cy<0||cx>=int(W)||cy>=int(H))continue;U&A=x2.ptr[cy*W+cx],&B=x2.ptr[cy*W+cx+W*H];A=max(A,half(vx)|k);B=max(B,half(vy)|k);}}
  U ds=0;for(U p=0;p<2;p++)for(U y=0;y<H;y++)for(U x=0;x<W;x++){U i=(p*H+y)*(W+1)+x;ds+=max(x1.ptr[i],x1.ptr[i+1])!=x2.ptr[(p*H+y)*W+x];}
  U k[51]{};auto F=[&](U i,float v){k[i]=bit_cast<U>(v);};
  U OW=W*2,OH=H*2;k[2]=k[6]=k[8]=OW;k[3]=k[7]=k[9]=OH;F(10,1.f/OW);F(11,1.f/OH);k[12]=k[16]=W;k[13]=k[17]=H;F(18,.5f);F(19,.5f);F(20,s);F(21,s);F(22,f(-.5f,.5f));F(23,f(-.5f,.5f));F(26,2);F(27,2);F(42,1.f/OW);F(43,1.f/OH);F(44,1.f/OW);F(45,1.f/OH);F(50,.5f);
  memcpy(cb.ptr,k,sizeof k);begin();
  U gx=(W+17)/16,gy=(H+17)/16;
  run(own,{{nullptr,mv.v},{nullptr,dp.v},{x2.b,nullptr,W*H*8},{m0.b},{cb.b}},nullptr,0,gx,gy);
  run(col,{{nullptr,mv.v},{nullptr,dp.v},{colSplat.b,nullptr,colBytes},{m1.b},{cb.b}},nullptr,0,gx,gy);
  VkBufferCopy c0{0,0,mapBytes},c1{0,mapBytes,mapBytes};vkCmdCopyBuffer(cmd,m0.b,out.b,1,&c0);vkCmdCopyBuffer(cmd,m1.b,out.b,1,&c1);barrier(true);submit();
  U dm=0,wr=0,holes=0;for(U i=0;i<mapBytes/4;i++){dm+=out.ptr[i]!=out.ptr[i+mapBytes/4];wr+=out.ptr[i]!=0x12345678;holes+=out.ptr[i]==0x7FFE7FFF;}
  printf("%ux%u seed %u: splat words apart %u, map words apart %u of %u written, %u holes\n",W,H,seed,ds,dm,wr,holes);bad+=ds+dm;total++;
  check(vkResetDescriptorPool(dev,desc,0));
 }
 printf(bad?"FAIL\n":"All %u the same\n",total);return !!bad;}
