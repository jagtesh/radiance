#include <stdint.h>
#include <stdio.h>
#include <assert.h>
#include "forest_metadata_observer.h"
int main(void){unsigned checks=0;for(int rows=1;rows<=16;++rows)for(int binary=0;binary<2;++binary){
 struct mc_forest_metadata m={.rows=rows};for(int i=0;i<rows;++i){int p=i?(binary?(i-1)/2:i-1):-1;m.parents[i]=p;m.depths[i]=p<0?0:m.depths[p]+1;m.masks[i]=(1u<<i)|(p<0?0:m.masks[p]);}
 int reverse[16],n=0;for(int node=rows-1;node>=0;node=m.parents[node])reverse[n++]=node;m.keep=n;for(int i=0;i<n;++i)m.path[i]=reverse[n-1-i];mc_validate_forest_metadata(&m,1);assert(!m.invalid);assert(!!m.branches==(binary&&rows>=3));assert(!!m.off_chain==(binary&&rows>=3));++checks;
 struct mc_forest_metadata bad=m;bad.parents[0]=0;mc_validate_forest_metadata(&bad,1);assert(bad.invalid);++checks;bad=m;bad.masks[rows-1]^=1;mc_validate_forest_metadata(&bad,1);assert(bad.invalid);++checks;bad=m;bad.depths[rows-1]++;mc_validate_forest_metadata(&bad,1);assert(bad.invalid);++checks;bad=m;bad.path[0]=rows;mc_validate_forest_metadata(&bad,1);assert(bad.invalid);++checks;
 if(rows>2){bad=m;bad.keep=2;bad.path[0]=0;bad.path[1]=rows-1;if(bad.parents[rows-1]!=0){mc_validate_forest_metadata(&bad,1);assert(bad.invalid);++checks;}}
 }
 printf("staged forest metadata validator PASS %u independent chain/binary cases and malformed root/depth/mask/path cases, rows1..16\n",checks);
}
