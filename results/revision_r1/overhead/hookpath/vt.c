#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/uio.h>
#include <sys/prctl.h>
int main(int argc,char**argv){
  const char*mode=argv[1]; int n=atoi(argv[2]);
  char name[16]; snprintf(name,16,"vt_%s",mode); prctl(PR_SET_NAME,name,0,0,0);
  char buf[4096]; memset(buf,'A',4096); struct iovec iov[2]={{buf,2048},{buf+2048,2048}};
  int fd=open("/root/overhead/hookpath/tfile",O_RDWR|O_CREAT,0644);
  if(ftruncate(fd,4096*n)){}; lseek(fd,0,SEEK_SET);
  usleep(200000);
  for(int i=0;i<n;i++){
    off_t o=(off_t)i*4096;
    if(!strcmp(mode,"write")) write(fd,buf,4096);
    else if(!strcmp(mode,"pwrite")) pwrite(fd,buf,4096,o);
    else if(!strcmp(mode,"writev")) writev(fd,iov,2);
    else if(!strcmp(mode,"pwritev")) pwritev(fd,iov,2,o);
    else if(!strcmp(mode,"pwritev2")) pwritev2(fd,iov,2,o,0);
    else if(!strcmp(mode,"read")) read(fd,buf,4096);
    else if(!strcmp(mode,"readv")) readv(fd,iov,2);
    else if(!strcmp(mode,"preadv")) preadv(fd,iov,2,o);
  }
  close(fd); return 0;
}
