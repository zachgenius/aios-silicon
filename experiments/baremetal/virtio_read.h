// q35 only. Transitional VirtIO block queue 0, polled, reads only.
static UINT32 in32(UINT16 p){
    UINT32 x;
    __asm__ volatile("inl %1,%0":"=a"(x):"Nd"(p):"memory");
    return x;
}
static UINT16 in16(UINT16 p){
    UINT16 x;
    __asm__ volatile("inw %1,%0":"=a"(x):"Nd"(p):"memory");
    return x;
}
static void out32(UINT16 p,UINT32 x){
    __asm__ volatile("outl %0,%1"::"a"(x),"Nd"(p):"memory");
}
static void out16(UINT16 p,UINT16 x){
    __asm__ volatile("outw %0,%1"::"a"(x),"Nd"(p):"memory");
}
static UINT32 config_read(UINT32 device,UINT32 off){
    out32(0xcf8,device|off);
    return in32(0xcfc);
}
struct desc { UINT64 buf; UINT32 size; UINT16 flags,next; };
struct completed { UINT32 id,size; };
struct header { UINT32 type,reserved; UINT64 sector; };
_Static_assert(sizeof(struct desc)==16 && sizeof(struct header)==16,"virtqueue ABI");
static unsigned char queue[32768] __attribute__((aligned(4096)));
static struct header read_op;
static volatile UINT8 io_status;

static void read_weights(unsigned char *arena){
#ifdef AIOS_DIRECT
#ifndef AIOS_WEIGHT_LBA
#define AIOS_WEIGHT_LBA 0
#define AIOS_DISK_SECTORS PROVIDER_SECTORS
#endif
    _Static_assert(AIOS_WEIGHT_LBA+PROVIDER_SECTORS<=AIOS_DISK_SECTORS,"weight partition");
    _Static_assert(((WEIGHT_BYTES+511ULL)&~511ULL)<=DATA_BYTES,"DMA extent");
#endif
    UINT32 device=0;
    unsigned seen=0;
    UINT16 io=0;
    // The provider occupies slot 7 on this fixture. Bus IDs vary by firmware.
    for(unsigned bus=0;bus<16;bus++){
        UINT32 id=0x80000000u|(bus<<16)|(7<<11);
        if(config_read(id,0)!=0x10011af4u || config_read(id,0x2c)!=0x00021af4u)continue;
        seen=1;
        UINT32 bar=config_read(id,0x10);
        if(!(bar&1) || bar<0x1000 || bar>0xff80 || !(config_read(id,4)&1))continue;
        UINT16 base=bar&~3u;
        seen=2;
        if(!(in32(base)&32))continue;
        seen=3;
        // The imported raw file can be rounded up to a 4 MiB LVM extent.
        UINT32 sectors=in32(base+20);
#ifdef AIOS_DIRECT
        if(sectors!=AIOS_DISK_SECTORS || in32(base+24))continue;
#else
        if((sectors!=PROVIDER_SECTORS
            && sectors!=((PROVIDER_SECTORS+8191)&~8191u)) || in32(base+24))continue;
#endif
        if(device)fail("ambiguous weight disk");
        device=id;io=base;
    }
    if(!device)fail(seen==0?"missing PCI disk":seen==1?"disk port":seen==2?"writable disk":"disk size");
    UINT16 command=config_read(device,4);
    port(io+18,0);
    if(read_port(io+18))fail("disk reset");
    out32(0xcf8,device|4);
    out16(0xcfc,command|4);
    port(io+18,1);
    port(io+18,3);
    out32(io+4,32);  // VIRTIO_BLK_F_RO
    out16(io+14,0);
    UINT16 n=in16(io+12);
    if(n<3 || n>1024 || (n&(n-1)))fail("queue size");
    struct desc *d=(struct desc*)queue;
    volatile UINT16 *avail=(volatile UINT16*)(d+n);
    volatile UINT16 *used=(volatile UINT16*)(((UINTN)(avail+3+n)+4095)&~4095ULL);
    volatile struct completed *done=(volatile struct completed*)(used+2);
    avail[0]=1;
    out32(io+8,(UINTN)queue>>12);
    if(in32(io+8)!=((UINTN)queue>>12))fail("queue address");
    port(io+18,7);
    if(read_port(io+18)!=7)fail("driver ready");
    UINT16 index=0;
    d[0]=(struct desc){(UINTN)&read_op,16,1,1};
    d[2]=(struct desc){(UINTN)&io_status,1,2,0};
    say("AIOS WEIGHTS\r\n");
    // The disk can exceed 4 GiB. Only each bounded descriptor is 32-bit.
    for(UINT64 offset=0;offset<WEIGHT_BYTES;){
        UINT64 left=WEIGHT_BYTES-offset;
        UINT32 bytes=left>1048576 ? 1048576 : (UINT32)left;
        bytes=(bytes+511)&~511u;
#ifdef AIOS_DIRECT
        read_op=(struct header){0,0,AIOS_WEIGHT_LBA+offset/512};
#else
        read_op=(struct header){0,0,2056+offset/512};
#endif
        d[1]=(struct desc){(UINTN)(arena+offset),bytes,3,2};
        io_status=0xff;
        UINT16 slot=index&(n-1);
        avail[2+slot]=0;
        __asm__ volatile("sfence":::"memory");
        avail[1]=++index;
        out16(io+16,0);
        UINT64 start=ticks();
        while(used[1]==(UINT16)(index-1)){
            if(ticks()-start>10000000000ULL)fail("disk timeout");
            __asm__ volatile("pause");
        }
        __asm__ volatile("lfence":::"memory");
        if(used[1]!=index || done[slot].id || done[slot].size!=bytes+1 || io_status)
            fail("disk completion");
        offset+=bytes;
    }
    port(io+18,0);
    if(read_port(io+18))fail("disk release");
    out32(0xcf8,device|4);
    out16(0xcfc,command);
    say("AIOS LOADED\r\n");
#ifdef AIOS_DIRECT
    UINT32 crc=~0u;
    for(UINTN i=0;i<WEIGHT_BYTES;i++)crc=crc_table[(crc^arena[i])&255]^(crc>>8);
    if(~crc!=EXPECTED_CRC)fail("weight CRC");
    for(UINTN i=WEIGHT_BYTES;i<PROVIDER_SECTORS*512ULL;i++)
        if(arena[i])fail("weight padding");
    say("AIOS VERIFIED CRC32\r\n");
#else
    for(unsigned i=0;i<sizeof(samples)/sizeof(samples[0]);i++)
        if(*(const UINT64*)(arena+samples[i].offset)!=samples[i].value)fail("weight sample");
#endif
}
