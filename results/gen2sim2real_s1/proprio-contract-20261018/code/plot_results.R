args <- commandArgs(trailingOnly=TRUE)
root <- normalizePath(args[1], winslash="/", mustWork=TRUE)
d <- read.csv(file.path(root,"episodes.csv"), stringsAsFactors=FALSE)
stopifnot(nrow(d)==20, all(d$asset %in% c("G01","A08")), all(d$arm %in% c("native","gs")))
draw <- function() {
  par(mfrow=c(1,2),mar=c(3.8,4.8,3,1),oma=c(3.2,0,0,0),family="sans")
  for(asset in c("G01","A08")) {
    x <- d[d$asset==asset,]
    plot(NA,xlim=c(.5,2.5),ylim=c(.5,5.5),xaxt="n",yaxt="n",xlab="Observation",ylab="Official initial-state index",bty="n",main=asset)
    axis(1,at=1:2,labels=c("Native","Gaussian"),tick=FALSE)
    axis(2,at=5:1,labels=15:19,las=1,tick=FALSE)
    for(i in 1:5) for(j in 1:2) {
      row <- x[x$state_id==14+i & x$arm==c("native","gs")[j],]
      stopifnot(nrow(row)==1)
      fill <- if(row$success==1) "#003f88" else "#e6e6e6"
      ink <- if(row$success==1) "white" else "#333333"
      y <- 6-i
      rect(j-.43,y-.42,j+.43,y+.42,col=fill,border="white",lwd=2)
      text(j,y+.12,if(row$success==1) "SUCCESS" else "HORIZON",col=ink,cex=.95,font=2)
      text(j,y-.17,paste0(row$policy_controls," controls"),col=ink,cex=.9)
    }
    a <- sum(x$success[x$arm=="native"]);b <- sum(x$success[x$arm=="gs"])
    mtext(paste0("Native ",a,"/5; Gaussian ",b,"/5"),side=3,line=.25,cex=.85)
  }
  mtext("Same full integration/controller state within each pair; original instantaneous BDDL success; CPU MuJoCo",side=1,outer=TRUE,line=.25,cex=.8)
  mtext("One task and five developmental initial states per asset; outcomes refer to each arm's own termination",side=1,outer=TRUE,line=1.3,cex=.8)
}
svg(file.path(root,"paired-outcomes.svg"),width=9,height=6.2);draw();dev.off()
pdf(file.path(root,"paired-outcomes.pdf"),width=9,height=6.2);draw();dev.off()
png(file.path(root,"paired-outcomes.png"),width=2700,height=1860,res=300);draw();dev.off()
cat("PASS: R measured paired-outcome figures\n")
