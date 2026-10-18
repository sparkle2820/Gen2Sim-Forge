args <- commandArgs(trailingOnly=TRUE)
root <- normalizePath(args[1], winslash="/", mustWork=TRUE)
out <- file.path(root, "figures", "results")
dir.create(out, recursive=TRUE, showWarnings=FALSE)
train <- read.csv(file.path(root, "raw", "training.csv"))
val <- read.csv(file.path(root, "raw", "validation.csv"))
stopifnot(nrow(train)==200, nrow(val)==24)
colors <- c(native="#00549e", gs="#cc7026")
draw <- function() {
  par(mfrow=c(1,3), mar=c(4.3,4.4,3.1,1.0), oma=c(4.5,0,0,0), family="sans")
  plot(NA,xlim=c(1,100),ylim=range(train$normalized_L1_fp32),xlab="Optimizer updates",ylab="Normalized action L1",main="Training minibatches (FP32)",bty="l")
  for(arm in c("native","gs")) {
    d <- train[train$training_arm==arm,]
    lines(d$optimizer_step,d$normalized_L1_fp32,col=adjustcolor(colors[arm],.35),lwd=.6)
    lines(d$optimizer_step,as.numeric(stats::filter(d$normalized_L1_fp32,rep(.1,10),sides=1)),col=colors[arm],lwd=1.8)
  }
  legend("topright",c("Native-trained","GS-trained"),col=colors,lty=1,lwd=2,bty="n",cex=.8)
  for(target in c("native","gs")) {
    d <- val[val$target_observation==target,]
    plot(NA,xlim=c(0,100),ylim=range(d$normalized_L1),xlab="Optimizer updates",ylab="Development L1 (BF16)",main=paste("Common",target,"target"),bty="l")
    baseline <- d$normalized_L1[d$optimizer_step==0][1]
    abline(h=baseline,col="#777777",lty=3)
    for(arm in c("native","gs")) {
      x <- d[d$training_arm==arm,]
      lines(x$optimizer_step,x$normalized_L1,type="b",pch=if(arm=="native")16 else 17,col=colors[arm],lty=if(arm=="native")1 else 2,lwd=1.5)
    }
  }
  mtext("One seed; 24 training / 24 development windows from disjoint demonstrations; frozen VLM and proprio projector",side=1,outer=TRUE,line=.5,cex=.85)
  mtext("Thin: raw minibatches; thick: trailing 10-update mean. Both final heads increase development L1 versus initialization.",side=1,outer=TRUE,line=1.7,cex=.85)
  mtext("Original LIBERO physics with paired appearance; these imitation metrics do not measure policy task success.",side=1,outer=TRUE,line=2.9,cex=.85)
}
svg(file.path(out,"head-pilot.svg"),width=13,height=5.2);draw();dev.off()
pdf(file.path(out,"head-pilot.pdf"),width=13,height=5.2);draw();dev.off()
png(file.path(out,"head-pilot.png"),width=3900,height=1560,res=300);draw();dev.off()
cat("PASS: measured fixed-feature action-head pilot figure\n")
