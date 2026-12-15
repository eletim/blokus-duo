/* Exact, growable, non-evicting per-search caches. Hash collisions compare full state+depth. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef CONTROL_HASH_MASK
#define CONTROL_HASH_MASK UINT64_MAX
#endif
typedef struct { unsigned char key[96]; uint64_t hash; double value; size_t start; int depth,flag,count; } ControlEntry;
typedef struct { ControlEntry *entries; size_t *slots; int *moves; size_t used,capacity,move_used,move_capacity,probes; } ControlMap;
static uint64_t control_hash(const void *key,size_t n,int depth) {
 const unsigned char *p=key; uint64_t h=0x9e3779b97f4a7c15ULL^(uint64_t)(int64_t)depth;
 for(size_t i=0;i<n;i+=8){ uint64_t x=0;memcpy(&x,p+i,n-i<8?n-i:8);h^=x+0x9e3779b97f4a7c15ULL;h*=0xbf58476d1ce4e5b9ULL;h^=h>>27; }
 return (h^(h>>31)) & CONTROL_HASH_MASK;
}
static void control_free(ControlMap *m){free(m->entries);free(m->slots);free(m->moves);memset(m,0,sizeof(*m));}
static void control_clear(ControlMap *m){if(m->slots)memset(m->slots,0,2*m->capacity*sizeof(size_t));m->used=0;m->move_used=0;m->probes=0;}
static ControlEntry *control_find(ControlMap *m,const void *key,size_t n,int depth){
 if(!m->capacity)return NULL;uint64_t h=control_hash(key,n,depth);size_t slot=h&(2*m->capacity-1);
 while(m->slots[slot]){m->probes++;ControlEntry *e=m->entries+m->slots[slot]-1;if(e->hash==h&&e->depth==depth&&!memcmp(e->key,key,n))return e;slot=(slot+1)&(2*m->capacity-1);}return NULL;
}
static int control_grow(ControlMap *m){
 size_t cap=m->capacity?2*m->capacity:1024;size_t *slots=calloc(2*cap,sizeof(size_t));if(!slots)return 0;
 ControlEntry *entries=realloc(m->entries,cap*sizeof(ControlEntry));if(!entries){free(slots);return 0;}
 m->entries=entries;for(size_t i=0;i<m->used;i++){size_t slot=entries[i].hash&(2*cap-1);while(slots[slot])slot=(slot+1)&(2*cap-1);slots[slot]=i+1;}
 free(m->slots);m->slots=slots;m->capacity=cap;return 1;
}
static ControlEntry *control_put(ControlMap *m,const void *key,size_t n,int depth){
 if(n>96)return NULL;ControlEntry *old=control_find(m,key,n,depth);if(old)return old;
 if(m->used==m->capacity&&!control_grow(m))return NULL;
 size_t idx=m->used++;ControlEntry *e=m->entries+idx;memset(e,0,sizeof(*e));memcpy(e->key,key,n);e->depth=depth;e->hash=control_hash(key,n,depth);
 size_t slot=e->hash&(2*m->capacity-1);while(m->slots[slot])slot=(slot+1)&(2*m->capacity-1);m->slots[slot]=idx+1;return e;
}
static int control_moves(ControlMap *m,size_t count){
 if(m->move_used+count<=m->move_capacity)return 1;size_t cap=m->move_capacity?m->move_capacity:8192;
 while(cap<m->move_used+count)cap*=2;int *p=realloc(m->moves,cap*sizeof(int));if(!p)return 0;m->moves=p;m->move_capacity=cap;return 1;
}
static size_t control_bytes(ControlMap *m){return m->capacity*(sizeof(ControlEntry)+2*sizeof(size_t))+m->move_capacity*sizeof(int);}
