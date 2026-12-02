
Save and run the valdo_coot_dnav.py script from the pipeline output directory with the folders:
blobs/
data/
vae/

The blobs/ folder should contain the results csv for example "run_L1_Aug23_11231filtered_blob_stats_tagged.csv"

The data/ folder should contain a refined/ directory with the refined pdbs. 
There should also be a ligands/ folder with a folder for each dataset containing the ligand pdb file and cif file. For example:
data/ligands/0041/FMOPL000358a.pdb
data/ligands/0041/FMOPL000358a.cif

In the vae/ folder make a new folder for the new modeled structures called:
modeled_structures/


Run the script using the command line:
$ coot --script valdo_coot_dnav_TS_v4.py

This will load in order of the blobs from the results csv:
The extrapolated map (ESF_8)
The difference map
The refined starting model
The ligand pdb at the blob coordinates listed in the csv 
The latest modeled structure if you had previously saved it. 


Once coot loads, open the python scripting window to navigate through the blobs. 
Calculate -> Scripting -> Python

To go to the next dataset:
$ dnav.next()
 
To go to a specific dataset:
$ dnav.goto("xxxx_x")
For example: dnav.goto("1554_0")

To go to the previous dataset:
$ dnav.prev()

Once you real-space-refine the ligand and adjust anything as needed, make sure to merge the ligand into the model!
$ dnav.merge()
(If there are multiple ligands in a dataset, you may have to manually merge.)

Once merged, save using:
$ dnav.save()
This saves the pdb in the vae/modeled_structures/ folder following the naming nomenclature of refine_xxxx_x_xxx-coot-x.pdb, for example refine_0041_0_001-coot-0.pdb. Every time you save a new version, the coot-x tag will increment up.

You can use the up arrow key in the python scripting window to pull up any previous commands to make navigation quicker.


