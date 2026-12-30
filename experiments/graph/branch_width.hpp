#pragma once
// E405. Combine two verified projection tables when constructing the indirect programs.
// Only the four-row register and eight-row matrix entries are reachable.
#ifdef AIOS_BRANCH_PANEL
#include "panel_image.inc"
#endif
namespace narrow {
#include "branch_reg.inc"
}
namespace wide {
#include "branch_mm.inc"
}
static_assert(size(narrow::patches)==size(wide::patches));
constexpr auto patches=[]{
    std::array<Patch,size(narrow::patches)> table{};
    for(size_t i=0;i<table.size();i++){
        const auto& a=narrow::patches[i];
        const auto& b=wide::patches[i];
        if(a.index!=b.index || a.k4>=narrow::alternatives || b.k8>=wide::alternatives)
            throw "incompatible branch projections";
        table[i]={a.index,a.k4,a.n4,unsigned(narrow::alternatives+b.k8),b.n8};
    }
    return table;
}();
constexpr size_t alternatives=narrow::alternatives+wide::alternatives;
constexpr const char* family="branch_width";
inline string projectionName(unsigned j){
    if(j<narrow::alternatives)return string(narrow::family)+to_string(j);
#ifdef AIOS_BRANCH_PANEL
    if(j-narrow::alternatives<panelUnits)return "panel"+to_string(j-narrow::alternatives);
#endif
    return string(wide::family)+to_string(j-narrow::alternatives);
}
