#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/sendfile.h>
#include <sys/prctl.h>
int main(int argc,char**argv){
  const char*mode=argv[1]; int n=atoi(argv[2]);
  char name[16]; snprintf(name,16,"vt_%s",mode); prctl(PR_SET_NAME,name,0,0,0);
  const char*S="/root/overhead/hookpath/src.bin", *D="/root/overhead/hookpath/dst.bin";
  int s=open(S,O_RDWR|O_CREAT,0644); if(ftruncate(s,4096L*n)){}
  void*al; if(posix_memalign(&al,4096,4096)){} memset(al,'B',4096);
  for(int i=0;i<n;i++) if(pwrite(s,al,4096,(off_t)i*4096)<0){}
  fsync(s); unlink(D); usleep(300000);
  if(!strcmp(mode,"cfr")){int d=open(D,O_WRONLY|O_CREAT,0644); for(int i=0;i<n;i++){loff_t a=(loff_t)i*4096,b=a; copy_file_range(s,&a,d,&b,4096,0);} close(d);}
  else if(!strcmp(mode,"sendfile")){int d=open(D,O_WRONLY|O_CREAT,0644); for(int i=0;i<n;i++){off_t a=(off_t)i*4096; sendfile(d,s,&a,4096);} close(d);}
  else if(!strcmp(mode,"mmap")){char*p=mmap(0,4096L*n,PROT_READ|PROT_WRITE,MAP_SHARED,s,0); for(int i=0;i<n;i++) memset(p+(long)i*4096,'C',4096); msync(p,4096L*n,MS_SYNC); munmap(p,4096L*n);}
  else if(!strcmp(mode,"odirect")){int d=open(D,O_WRONLY|O_CREAT|O_DIRECT,0644); for(int i=0;i<n;i++) if(pwrite(d,al,4096,(off_t)i*4096)<0){perror("od");break;} close(d);}
  close(s); return 0;
}
