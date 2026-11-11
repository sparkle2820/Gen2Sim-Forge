# R079 measured paired batches. Input rows: pair, arm, wall_s, gpu_slot_hours.
# Run from this directory: Rscript plot.R [figure_data.csv]
args <- commandArgs(trailingOnly=TRUE)
input <- if(length(args)) args[1] else 'figure_data.csv'
d <- read.csv(input, stringsAsFactors=FALSE)
stopifnot(all(c('pair','arm','wall_s','gpu_slot_hours') %in% names(d)), nrow(d)==6,
          all(sort(unique(d$arm))==c('A','B')), all(is.finite(d$wall_s)),
          all(is.finite(d$gpu_slot_hours)))
d <- d[order(d$pair,d$arm),]
stopifnot(all(table(d$pair)==2))
cols <- c('#54778C','#B56B43','#758B53')
draw <- function() {
  par(mfrow=c(1,2), mar=c(4.4,4.6,2.2,1), oma=c(0.3,0.2,0,0.2),
      family='sans', cex=1, las=1, bty='l', xaxs='i', yaxs='i')
  for(metric in c('wall_s','gpu_slot_hours')) {
    y <- d[[metric]] * if(metric=='gpu_slot_hours') 3600 else 1
    ymax <- max(y)*1.19
    plot(NA, xlim=c(.7,2.3), ylim=c(0,ymax), xaxt='n',
         xlab='', ylab=if(metric=='wall_s') 'Batch wall time (s)' else 'GPU slot occupancy (s)' )
    abline(h=pretty(c(0,ymax)),col='#E9ECEE',lwd=.7)
    axis(1, at=1:2, labels=c('A: CPU LP4','B: GPU EGL'), tick=FALSE)
    for(i in seq_along(unique(d$pair))) {
      q <- d[d$pair==unique(d$pair)[i],]; q <- q[match(c('A','B'),q$arm),]
      lines(1:2,q[[metric]] * if(metric=='gpu_slot_hours') 3600 else 1,col=cols[i],lwd=1.6,lty=i)
      points(1:2,q[[metric]] * if(metric=='gpu_slot_hours') 3600 else 1,col=cols[i],pch=c(16,17)[1:2],cex=1.1)
    }
    mtext(if(metric=='wall_s') 'A  Complete batch' else 'B  Serialized GPU work',side=3,
          adj=0,font=2,line=.7,cex=1.02)
    legend('bottomright',legend=paste('Pair',unique(d$pair)),col=cols,pch=16,lty=1:3,
           bty='n',cex=.78,seg.len=1.5,inset=c(.01,0))
  }
}
png('paired-batches.png',width=2400,height=1080,res=300,type='cairo');draw();dev.off()
cairo_pdf('paired-batches.pdf',width=8,height=3.6);draw();dev.off()
svg('paired-batches.svg',width=8,height=3.6);draw();dev.off()
