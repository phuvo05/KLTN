"""Recreate all synthetic pilot results."""
from run import main,options
for scenario in ['clean','noise','drift']:
    main(options(['--scenario',scenario,'--seeds','10','--out','results/'+scenario]))
main(options(['--mods','3','--seeds','5','--out','results/tri']))
