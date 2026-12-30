"""Run from the repository root with Python 3 and a C++23 compiler.
Use the real tab callbacks with a fake OptiScaler settings store, without a game.
"""
from pathlib import Path
import tempfile
import subprocess as sp
s=Path('src/Plugin.cpp').read_text()
h=Path('src/Plugin.h').read_text()
target=Path('src/aco/Direct22.h').read_text()
def part(a,b,code=s):
    i=code.index(a)
    return code[i:code.index(b,i)]
cpp=r'''
#include <cassert>
#include <cmath>
#include <limits>
#include <cstdint>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <format>
#include <span>
#include <string>
#include <map>
#include <vector>
#include <iostream>
#include "XeFGModels.h"
#include "aco/DirectTargets.h"
using UINT=unsigned int;
namespace Aco22 {''' + part('struct Target','inline bool Native()',target)+r'''
}
''' + part('namespace Plugin','// One real frame of the frame generator that ran last',h) +r'''
const char* HudlessName(){return "HUDless";}
}
std::mutex mutex;
std::string acoFault;
struct {int model=18;} status;
struct Mock {
    std::vector<std::string> labels;
    std::map<std::string,bool> saved;
    std::string click;
    std::map<std::string,int> ints;
    std::map<std::string,float> floats;
    bool disabled=false;
    bool variantDisabled=false;
    bool Checkbox(std::string key, bool* value){
        labels.push_back(key);
        if(click!=key||disabled) return false;
        *value=!*value; return true;
    }
    bool Button(std::string key){labels.push_back(key);return !disabled&&click==key;}
    bool Combo(std::string k,int* item,const char*const* names,int n,const bool* disabledItems){
        labels.push_back(k); assert(*item<n);
        if(k=="U-Net resolution" && click=="Choose CUDA half"){
            assert(!disabled&&n==3&&!disabledItems[0]&&disabledItems[1]&&!disabledItems[2]);
            *item=2;return true;
        }
        if(k=="Variant") variantDisabled=disabled;
        if(k=="Model"){
            assert(Plugin::intel||Plugin::model16);
            if(Plugin::intel){
                assert(n==5&&std::string(names[1]).starts_with("17, ")&&std::string(names[2]).starts_with("15, "));
                assert(disabledItems[1]==!Plugin::cmModels);
                assert(disabledItems[2]==(!Plugin::cmModels||Plugin::ModelFailed(15)));
                assert(disabledItems[4]==!Plugin::model16);
                if(click=="Choose Intel MFG" && !disabledItems[2]){*item=2;return true;}
            } else {
                assert(n==3&&!disabledItems[2]&&std::string(names[2]).starts_with("16, "));
            }
        }
        if(k=="Model"||k=="Variant") assert(std::string(names[*item])=="Auto");
        return false;
    }
    void Disabled(bool b){disabled=b;}
    void SetBool(int,const char* key,bool val){saved[key]=val;}
    bool GetBool(int,const char* key,bool def){return saved.contains(key)?saved[key]:def;}
    void SetInt(int,const char* k,int v){ints[k]=v;}
    int GetInt(int,const char* k,int v){return ints.contains(k)?ints[k]:v;}
    void SetFloat(int,const char* k,float v){floats[k]=v;}
    float GetFloat(int,const char* k,float v){return floats.contains(k)?floats[k]:v;}
    void Section(const char* label){labels.push_back(label);}
    void Text(const char*){}
    void TextDisabled(const char*){}
    void TextColored(float,float,float,float,const char* text){labels.push_back(text);}
    void ItemTooltip(const char*){}
    void SameLine(){}
    bool SliderInt(const char*,int*,int,int,const char*){return false;}
    bool SliderFloat(const char*,float*,float,float,const char*){return false;}
} mock;
auto api=&mock;
int self=0;
namespace XeFGModel16 {bool Available(){return false;}}
namespace Timing {int resets=0;void ResetWindow(){++resets;} struct M{bool running=false;}; M state; M MeasureState(){return state;}}
namespace NetworkPort {unsigned resets=0; void ResetReuse(){resets++;}}
namespace Log {void Info(const char*,const char* =nullptr){}}
void SetReuseMotion(float x){Plugin::options.reuseMotion=x;}
''' +part('std::string ModelName','const char* VariantName')+part('std::string CleanUiSource','void DrawStatus()')+part('void DrawSettings()','void DrawTab') +r'''
void startup(){
    Plugin::options.sharpBlend=Plugin::options.cleanUi=true;
    LoadLossy();
''' +part('Plugin::options.acoEnabled = api->GetBool','return api->RegisterTab') +r'''
}
'''+part('void Plugin::LeaveWarpsOff()','// The mods in the game').replace('Plugin::LeaveWarpsOff','LeaveWarpsOff').replace('options.cleanUi =','Plugin::options.cleanUi =').replace('= options.','= Plugin::options.').replace('warpsByCleanUi','Plugin::warpsByCleanUi')+r'''
void draw(std::string key={}){
    mock.click=key;
    mock.labels.clear();
    DrawSettings();
    DrawAdvanced();
    DrawDebug();
    assert(!mock.disabled);
}
bool shows(std::string k){return std::ranges::find(mock.labels,k)!=mock.labels.end();}
void quality(bool q){
    auto& o=Plugin::options;
    assert(o.fastWarp==q&&o.opticalCompose==q&&o.fastNetworks==q);
    assert(o.sharpBlend==q&&o.cleanUi==q&&o.skipWaits==q&&o.directOutput==(q?2:0)&&o.mfgCopies==q);
    assert(o.shareFlows);
}
int main(){
    using namespace Plugin;
    auto& o=options;
    dotProducts=Xmx::Supported;halfInputsUsable=true;
    startup(); draw();quality(true);
    assert(o.halfInputs&&o.uiInterpolation&&o.deepReuse==1&&o.unetScale==0);
    for(auto& row:mock.labels)std::cout<<row<<" | ";
    std::cout<<std::endl;
    const std::vector<std::string> expected={"Settings","Variant","UI interpolation","Advanced","Debug","Debug lines","Show Cleaner UI detection","Per-dispatch profile (log)"};
    assert(mock.labels==expected&&!mock.variantDisabled);
    // What older builds saved as off comes on, the menu has nothing to turn it on with
    mock.saved["QualityTweaks"]=mock.saved["PerformanceTweaks"]=mock.saved["Tweaks"]=false;
    startup();draw();quality(true);assert(o.halfInputs);
    assert(!shows("Maximum savings")&&!shows("Cleaner UI"));
    draw("Advanced");
    assert(shows("Cleaner UI")&&shows("Sharper motion")&&shows("Lossy options")&&!shows("Maximum savings"));
    assert(std::ranges::find(mock.labels,"Sharper motion")<std::ranges::find(mock.labels,"Lossy options"));
    assert(!shows("ACO") && !o.UseDedicatedAco()); // on by default, only where it runs
    // Not on Linux, even if a build before this one saved it on.
    mock.saved["AdvancedACO"]=mock.saved["AdvancedACORadv"]=true;
    startup();draw();assert(!shows("ACO")&&!o.UseDedicatedAco());
    quality(true);Timing::resets=0;
    o.acoDxAvailable=true;
    draw();assert(shows("ACO")&&o.UseDedicatedAco());
    acoStatus=3;acoUNet=3;
    draw("ACO");assert(Timing::resets==1&&shows("ACO")&&!o.acoEnabled&&!acoStatus&&!acoUNet);quality(true);
    assert(std::ranges::find(mock.labels,"ACO")<std::ranges::find(mock.labels,"Lossy options"));
    o.acoEnabled=true;startup();assert(!o.acoEnabled);
    o.acoDxStatus=1;
    draw("ACO");assert(Timing::resets==2&&shows("ACO")&&o.acoEnabled&&!o.acoDxStatus);
    Timing::state.running=true;draw("ACO");assert(o.acoEnabled);Timing::state.running=false;
    o.acoDxAvailable=false;draw();assert(!shows("ACO")&&!o.UseDedicatedAco());
    std::cout<<"PASS ACO on native DX12, toggle and persistence, hidden elsewhere."<<std::endl;
    draw("Cleaner UI");assert(!o.cleanUi&&o.sharpBlend);
    startup();assert(!o.cleanUi&&o.sharpBlend);
    draw("Cleaner UI");draw("Sharper motion");startup();assert(!o.sharpBlend&&o.cleanUi);
    draw("Lossy options"); assert(shows("Maximum savings")&&shows("Restore defaults")&&!shows("Apply recommended"));
    offers.unetScale=true;offers.unetThreeQuarters=false;
    draw("Choose CUDA half");assert(o.unetScale==2&&mock.ints["UNetScale"]==2);
    draw("Lossy options");assert(o.unetScale==0);
    draw("Lossy options");assert(o.unetScale==2);
    draw("Restore defaults");assert(o.unetScale==0&&!lossyEnabled);draw("Lossy options");
    draw("Maximum savings");
    const auto maximum=[&](){assert(o.halfInputs&&o.deepReuse==6&&o.coarseReuse==6&&o.refineReuse==6&&o.unetScale==2&&o.columnSplat&&o.reuseStagger);};
    const auto full=[&](){assert(o.deepReuse==1&&o.coarseReuse==1&&o.refineReuse==1&&o.unetScale==0&&!o.columnSplat&&!o.unetSideHalf&&!o.reuseStagger&&o.reuseMotion==0.01f);};
    maximum();
    draw("Side frames' U-Net at 1/2 (3X and up)");assert(o.unetSideHalf);
    draw("Advanced");assert(shows("Lossy options active")&&!shows("Maximum savings"));maximum();
    draw("Advanced");Timing::state.running=true;draw("Lossy options");maximum();assert(!shows("Maximum savings"));
    Timing::state.running=false;
    offers.columnSplat=offers.reuse=offers.unetScale=false;
    unsigned before=NetworkPort::resets;
    draw("Lossy options");assert(!shows("Maximum savings"));full();assert(NetworkPort::resets>before);
    assert(mock.saved.at("LossyEnabled")==false);
    startup();full();assert(!lossyEnabled);
    draw("Lossy options");maximum();assert(o.unetSideHalf);
    startup();maximum();assert(o.unetSideHalf&&lossyEnabled);
    draw("Restore defaults");full();assert(!lossyEnabled&&o.halfInputs&&!o.sharpBlend&&o.cleanUi);
    startup();full();assert(!lossyEnabled&&o.halfInputs&&!o.sharpBlend&&o.cleanUi);
    offers.columnSplat=offers.reuse=offers.unetScale=true;
    draw("Lossy options");full();
    draw("Maximum savings");draw("Lossy options");full();draw("Lossy options");maximum();
    draw("Restore defaults");draw("Sharper motion");quality(true);
    mock.saved.erase("LossyEnabled");
    mock.ints["DeepReuse"]=99;mock.ints["RefineReuse"]=-1;mock.ints["UNetScale"]=3;
    mock.floats["ReuseTurnStep"]=std::numeric_limits<float>::quiet_NaN();
    startup();assert(lossyEnabled&&o.deepReuse==6&&o.refineReuse==1&&o.unetScale==2&&o.reuseMotion==0.01f);
    draw("Restore defaults");startup();full();
    hudlessProvided=true;o.uiInterpolation=false;draw("Cleaner UI");assert(o.cleanUi);
    hudlessProvided=false;o.uiInterpolation=true;offers.defaultNetwork=false;draw("Sharper motion");assert(o.sharpBlend);
    offers.defaultNetwork=true;
    draw("Advanced");assert(!shows("Cleaner UI")&&!shows("Lossy options active"));
    std::cout<<"PASS individual quality controls, master switch, reset, persistence, legacy and invalid values, hidden options and locks."<<std::endl;
    // Status' line for Cleaner UI: short in every state
    o.cleanUi=o.uiInterpolation=true;offers.cleanUi=true;hudlessProvided=true;
    for(int active=0;active<6;++active){o.cleanUiActive=active;assert(!CleanUiState().empty()&&CleanUiState().size()<60);}
    o.cleanUiActive=2;assert(CleanUiState()=="using HUDless");
    o.cleanUiActive=1;assert(CleanUiState()=="using UI detection");
    o.uiInterpolation=false;assert(CleanUiState()=="idle, UI interpolation is off");o.uiInterpolation=true;
    offers.defaultNetwork=false;assert(CleanUiState()=="only with model 18");offers.defaultNetwork=true;
    o.cleanUiActive=0;hudlessProvided=false;
    draw("Debug lines");assert(o.debugLines);
    draw("Show Cleaner UI detection");assert(o.cleanUiOverlay);draw("Show Cleaner UI detection");assert(!o.cleanUiOverlay);
    draw("Per-dispatch profile (log)");assert(o.profile);
    for(bool isIntel:{false,true})for(bool has16:{false,true})for(bool extension:{false,true}){
        intel=isIntel;model16=has16;cmModels=extension;
        status.model=isIntel&&extension?17:18;
        draw();assert(shows("Model")==bool(isIntel||has16));assert(shows("Variant"));
        assert(mock.variantDisabled==(status.model==17));
    }
    intel=true;cmModels=true;model16=false;hasXmx=true;status.model=17;
    draw("Choose Intel MFG");assert(o.model==15&&shows("Model"));
    o.model=0;SetModelFailed(15);draw("Choose Intel MFG");assert(o.model==0);
    failedModels=0;cmModels=false;draw("Choose Intel MFG");assert(o.model==0&&shows("Model"));
    // Intel: the warps are off until Cleaner UI turns them on, and an older build's choice of Quality tweaks holds
    status.model=18;
    const auto intelStart=[&](){o.fastWarp=o.opticalCompose=true;warpsByCleanUi=false;startup();::LeaveWarpsOff();};
    const auto warps=[&](bool on){assert(o.fastWarp==on&&o.opticalCompose==on&&o.cleanUi==on);};
    for(const char* key:{"QualityTweaks","AdvancedCleanerUI"})mock.saved.erase(key);
    intelStart();warps(false);
    mock.saved["QualityTweaks"]=false;intelStart();warps(false);
    draw("Advanced");assert(shows("Cleaner UI"));
    draw("Cleaner UI");warps(true);intelStart();warps(true);
    draw("Cleaner UI");warps(false);intelStart();warps(false);
    mock.saved["QualityTweaks"]=true;intelStart();assert(o.fastWarp&&o.opticalCompose&&!o.cleanUi&&!warpsByCleanUi);
    draw("Cleaner UI");warps(true);draw("Cleaner UI");assert(o.fastWarp&&!o.cleanUi);
    draw("Advanced");
    std::cout<<"PASS Intel's warps with Cleaner UI."<<std::endl;
    std::cout<<"PASS eight menu cases, Intel 15 MFG selection, failed model and CM fallback."<<std::endl;
    intel=false;status.model=18;vulkan=true;vkd3dVulkanAvailable=true;draw();assert(!shows("Model")&&!mock.variantDisabled&&shows("Run on vkd3d-proton's Vulkan device"));
    using namespace Aco22;
    int count=0;
    for(unsigned id=0;id<65536;++id){
        assert(!Select(0x10de0000|id).object&&!Select(0x80860000|id).object);
        if(Select(0x10020000|id).object)count++;
    }
    assert(count==27);
    for(auto [pci,id]:std::map<unsigned,int>{{0x73bf,0x36},{0x73df,0x37},{0x73ff,0x38},{0x163f,0x39},{0x743f,0x3e},{0x1681,0x3d},{0x1506,0x45}})
        assert(Select(0x10020000|pci).object[48]==id);
    std::cout<<"PASS menu, persistence, AMD/Intel/Proton, 7 targets and "<<count<<" PCI IDs."<<std::endl;
}
'''
tmp=tempfile.TemporaryDirectory()
lab=Path(tmp.name)
(lab/'testui.cpp').write_text(cpp)
sp.run(['g++','-std=c++23','-O0','-Isrc',str(lab/'testui.cpp'),'-o',str(lab/'testui')],check=True)
sp.run([str(lab/'testui')],check=True)
