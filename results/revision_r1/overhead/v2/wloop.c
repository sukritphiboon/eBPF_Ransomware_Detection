/* wloop.c - per-call cost of pwrite()/pread() on a page-cache-resident file.
   usage: wloop write|read N REGION_MB PATH
   Prints one JSON line: {"mode":..,"n":..,"total_s":..,"ns_per_op":..}
   The file is created and pre-filled (untimed) so every timed call hits the page cache. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/prctl.h>
static double now(void){struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9;}
int main(int argc,char**argv){
  if(argc<5){fprintf(stderr,"usage\n");return 2;}
  const char*mode=argv[1]; long n=atol(argv[2]); long mb=atol(argv[3]); const char*path=argv[4];
  prctl(PR_SET_NAME,"wloop",0,0,0);
  long pages=mb*256; char buf[4096]; memset(buf,'W',sizeof buf);
  int fd=open(path,O_RDWR|O_CREAT|O_TRUNC,0644); if(fd<0){perror("open");return 1;}
  for(long i=0;i<pages;i++) if(pwrite(fd,buf,4096,i*4096L)!=4096){perror("prefill");return 1;}
  for(long i=0;i<pages;i++) if(pread(fd,buf,4096,i*4096L)!=4096){perror("pretouch");return 1;}
  int w=!strcmp(mode,"write");
  double t0=now();
  for(long i=0;i<n;i++){
    off_t o=(i%pages)*4096L;
    ssize_t r = w ? pwrite(fd,buf,4096,o) : pread(fd,buf,4096,o);
    if(r!=4096){perror("op");return 1;}
  }
  double t1=now();
  close(fd); unlink(path);
  printf("{\"mode\":\"%s\",\"n\":%ld,\"total_s\":%.6f,\"ns_per_op\":%.2f}\n",mode,n,t1-t0,(t1-t0)*1e9/n);
  return 0;
}
