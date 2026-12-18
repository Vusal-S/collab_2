info_title=system("type info.txt")
info_title=trim(info_title)

safe_name=""
do for [i=1:strlen(info_title)] {
    c=substr(info_title, i, i)
    if (c eq ":") { c="_" }
    safe_name=safe_name . c
}
out_file=safe_name . ".pdf"

set terminal pdf size 10, 8
set output out_file

set multiplot layout 2,1 title info_title font ",11"

set xlabel "x"
set ylabel "y"
set grid
plot "sin_approx.txt" using 1:2 with lines lw 2 lc rgb "#1f77b4" title "sin(x)", \
     "sin_approx.txt" using 1:3 with lines lw 2 lc rgb "#d62728" title "Net"


set xlabel "Epoch"
set ylabel "Loss"
set grid
plot "loss.txt" using 1:2 with lines lw 2 lc rgb "#1f77b4" title "Train Loss"

unset multiplot
set output
