#include "nnue_control_map.h"
#include <assert.h>
#include <stdio.h>
#ifndef CONTROL_TEST_COUNT
#define CONTROL_TEST_COUNT 50000
#endif
int main(void){
 ControlMap m={0};uint64_t key[11]={0};
 for(int round=0;round<3;round++){
  for(int i=0;i<CONTROL_TEST_COUNT;i++){
   key[0]=i;key[10]=i*17;ControlEntry *e=control_put(&m,key,sizeof(key),i%51-2);assert(e);e->value=i*.25;e->flag=i%3-1;
   int allocated=control_moves(&m,8);assert(allocated);if(!allocated)return 2;e->start=m.move_used;e->count=8;for(int j=0;j<8;j++)m.moves[m.move_used++]=i+j;
  }
  for(int i=0;i<CONTROL_TEST_COUNT;i++){
   key[0]=i;key[10]=i*17;ControlEntry *e=control_find(&m,key,sizeof(key),i%51-2);assert(e&&e->value==i*.25&&e->flag==i%3-1);for(int j=0;j<8;j++)assert(m.moves[e->start+j]==i+j);
   key[10]++;assert(!control_find(&m,key,sizeof(key),i%51-2));
  }
  assert(m.used==CONTROL_TEST_COUNT);printf("round%d entries=%zu bytes=%zu probes=%zu\n",round,m.used,control_bytes(&m),m.probes);control_clear(&m);assert(!control_find(&m,key,sizeof(key),-1));
 }
 control_free(&m);assert(m.entries==NULL&&m.moves==NULL&&m.capacity==0);return 0;
}
