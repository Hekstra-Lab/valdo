import glob
class MyPanddaInspector:
  def __init__(self, tracker_object, dsets_csv):
    self.idx=0
    self.dset_dictionary=[]
    self.dset_key_array=[]
    self.l = []

    ## update dset_dictionary, and dset_key_array
    self.parse_input_csv(dsets_csv)

    self.imol_tracker = tracker_object
    self.length=len(self.dset_key_array)
  ### end of __init__
  
  def start(self):
    self.imol_tracker.clear_imols()
    self.load_files()
    #
  ### end of start

  def parse_input_csv(self,fh_dsets_csv):
  	with open(fh_dsets_csv,'r') as f:
  		next(f)
  		for line in f:
  			line_arr = line.split(',')
  			self.dset_dictionary.append([line_arr[1],line_arr[5],line_arr[6],line_arr[7].rstrip('\r\n')])
  			self.dset_key_array.append(line_arr[1])
  ### end of parse_input_csv
    
  def next(self):
    if self.idx < (self.length - 1):
      self.idx += 1
      self.imol_tracker.clear_imols()
      self.load_files()
      print(self.idx)
    else:
      self.idx=0
      print("looping around to first dset")
      self.imol_tracker.clear_imols()
      self.load_files()
      print(self.idx)
  ### end of next  

  def prev(self):
    if self.idx > 0:
      self.idx -= 1
      self.imol_tracker.clear_imols()
      self.load_files()
      print(self.idx)
    else:
      self.idx = (self.length - 1)
      print ("looping around to the last dset")
      self.imol_tracker.clear_imols()
      self.load_files()
      print(self.idx)
  ### end of prev

  def goto(self, goto_name):
    try:
      self.idx=self.dset_key_array.index(goto_name)
      self.imol_tracker.clear_imols()
      self.load_files()
      print(self.idx)
    except ValueError:
      print("Error could not find dset with name: %s"%goto_name)
  ### end of goto

  def load_files(self):
    ###colour_yellow = 25
    ###colour_green = 100
    # dset_zname,dset_yname,one_minus_bdc,imol_tracker

    model_dir="data/refined"
    map_dir="vae/reconstructed_w_phases"
    lig_dir="data/ligands"
    new_model_dir="vae/modeled_structures"

    dset_zname = self.dset_key_array[self.idx]
    dset_yname = self.dset_key_array[self.idx].split("_")[0]
    coord_x = self.dset_dictionary[self.idx][1]
    coord_y = self.dset_dictionary[self.idx][2]
    coord_z = self.dset_dictionary[self.idx][3]
    x = float(coord_x)
    y = float(coord_y)
    z = float(coord_z)
    #xyz=self.dset_dictionary[dset_zname][1]
    #lig= self.dset_dictionary[dset_zname][4]
    lig_cif_path = lig_dir + "/" + dset_yname + "/*.cif"
    lig_cif = glob.glob(lig_cif_path)
    file_names= [os.path.splitext(os.path.basename(file))[0] for file in lig_cif]
    lig="\n".join(file_names)
    #lig_pdb_path = lig_dir + "/" + dset_yname + "/*.pdb"
    #lig_pdb = glob.glob(lig_pdb_path)

    new_model_path = new_model_dir + "/refine_" + dset_zname + "_001-coot*.pdb"
    files = glob.glob(new_model_path)
    pattern = re.compile(r'coot-(\d+)\.pdb')
    if files:
      max_file = max(files, key=lambda f: int(pattern.search(f).group(1)))
    else:
      max_file = 'n/a'  # No files found


    #self.imol_tracker.idx = handle_read_draw_molecule_with_recentre("%s/%s/%s-pandda-input.pdb"%(rt_model_dir,dset_zname,dset_zname),1)
    #self.imol_tracker.imol_increment("model")
    #set_bond_colour_rotation_for_molecule(self.imol_tracker.model_list[0],25)

    self.imol_tracker.idx = handle_read_draw_molecule_with_recentre("%s"%(max_file),1)
    self.imol_tracker.imol_increment("model")
    set_bond_colour_rotation_for_molecule(self.imol_tracker.model_list[0],100)

    self.imol_tracker.idx = handle_read_draw_molecule_with_recentre("%s/refine_%s_001.pdb"%(model_dir,dset_zname),1)
    self.imol_tracker.imol_increment("model")
    set_bond_colour_rotation_for_molecule(self.imol_tracker.model_list[0],100)

    set_draw_hydrogens(self.imol_tracker.model_list[0],0)

    set_rotation_center(x,y,z)
    #set_rotation_center("%s,%s,%s"%(float(coord_x),float(coord_y),float(coord_z)))
    #set_rotation_center("%s"%(xyz))

    self.imol_tracker.idx = handle_read_draw_molecule_and_move_molecule_here("%s/%s/%s.pdb"%(lig_dir,dset_yname,lig))
    self.imol_tracker.imol_increment("model")
    read_cif_dictionary("%s/%s/%s.cif"%(lig_dir,dset_yname,lig))

    #simple_lsq_match(1,999,"A",my_imol_model_list[0],1,999,"A",my_imol_model_list[1],"all")
    #simple_lsq_match(1,999,"A",self.imol_tracker.model_list[0],1,999,"A",self.imol_tracker.model_list[1],"all")

    self.imol_tracker.idx = make_and_draw_map("%s/%s.mtz"%(map_dir,dset_zname),"/reciprocalspaceship/reciprocalspaceship/ESF_8","/reciprocalspaceship/reciprocalspaceship/refine_PH2FOFCWT","",0,0)
    self.imol_tracker.imol_increment("map")
    set_map_colour(self.imol_tracker.map_list[0],100./255,180./255,210./255)

    self.imol_tracker.idx = make_and_draw_map("%s/%s.mtz"%(map_dir,dset_zname),"/reciprocalspaceship/reciprocalspaceship/WDF","/reciprocalspaceship/reciprocalspaceship/refine_PH2FOFCWT","",0,1)
    self.imol_tracker.imol_increment("map")

    jiggle_fit_active_residue()

    print(self.imol_tracker.idx)
    print(self.imol_tracker.model_list)
    print(self.imol_tracker.map_list)
  ### end of load_files

  def lsq_ymap(self):
    dset_zname = self.dset_key_array[self.idx]
    dset_yname = self.dset_dictionary[dset_zname][0]
    model_dir="data/refined"
    self.imol_tracker.idx = handle_read_draw_molecule_with_recentre("%s/%s.pdb"%(model_dir,dset_yname),0)
    self.imol_tracker.imol_increment("model")
    self.imol_tracker.idx = transform_map_using_lsq_matrix(self.imol_tracker.model_list[0],"A",1,300,self.imol_tracker.model_list[2],"A",1,300,self.imol_tracker.map_list[1],(rotation_centre_position(0),rotation_centre_position(1),rotation_centre_position(2)),15)
    self.imol_tracker.imol_increment("map")
    set_map_colour(self.imol_tracker.map_list[1],35./255,85./255,160./255)
    set_scrollable_map(self.imol_tracker.map_list[0])
    set_map_displayed(self.imol_tracker.map_list[1],0)
    set_mol_displayed(self.imol_tracker.model_list[2],0)
  ### end of lsq_ymap

  def merge(self):
    model_dir="data/refined"
    map_dir="vae/reconstructed_w_phases"
    lig_dir="data/ligands"
    new_model_dir="vae/modeled_structures"
    dset_zname = self.dset_key_array[self.idx]
    dset_yname = self.dset_key_array[self.idx].split("_")[0]

    #lig_cif_path = lig_dir + "/" + dset_yname + "/*.cif"
    #lig_cif = glob.glob(lig_cif_path)
    #file_names= [os.path.splitext(os.path.basename(file))[0] for file in lig_cif]
    #lig="\n".join(file_names)

    merge_molecules([self.imol_tracker.model_list[2]], self.imol_tracker.model_list[1])
  ### end of merge


  def save(self):
    model_dir="data/refined"
    map_dir="vae/reconstructed_w_phases"
    lig_dir="data/ligands"
    new_model_dir="vae/modeled_structures"
    dset_zname = self.dset_key_array[self.idx]
    dset_yname = self.dset_key_array[self.idx].split("_")[0]

    new_model_path = new_model_dir + "/refine_" + dset_zname + "_001-coot*.pdb"
    files = glob.glob(new_model_path)
    pattern = re.compile(r'coot-(\d+)\.pdb')
    if files:
      coot_numbers = [int(pattern.search(f).group(1)) for f in files if pattern.search(f)]
      max_coot = max(coot_numbers) if coot_numbers else -1  # -1 if no numbers found
      next_coot_number = max_coot + 1
    else:
      next_coot_number = 0
    #new_model_name = f"{new_model_dir}/refine_{dset_zname}_001-coot-{next_coot_number}.pdb"


    save_coordinates(self.imol_tracker.model_list[0], '%s/refine_%s_001-coot-%s.pdb'%(new_model_dir,dset_zname,next_coot_number))
  ### end of save

    


### End of class MyPanddaInspector

class MyPanddaImolTracker:
  def __init__(self):
    self.idx=0
    self.model_list=[]
    self.map_list=[]
  ### end of __init__

  def imol_increment(self,mode):
    print(mode)
    if mode=="model":
      self.model_list.append(self.idx)
      #self.idx += 1
    elif mode=="map":
      self.map_list.append(self.idx)
      #self.idx += 1
  ### end of imol_increment

  def clear_imols(self):
    for i_mol in self.model_list:
      close_molecule(i_mol)
    for i_map in self.map_list:
      close_molecule(i_map)
    self.model_list=[]
    self.map_list=[]
  ### end of clear_imols
### End of class MyPanddaImolTracker

def coot_customisation():
  set_nomenclature_errors_on_read("ignore")
  set_recentre_on_read_pdb(0)
  set_show_symmetry_master(1)
  set_symmetry_shift_search_size(2)
  set_colour_map_rotation_for_map(0.0)
  set_colour_map_rotation_on_read_pdb(0.0)
  set_colour_map_rotation_on_read_pdb_flag(1)
  set_colour_map_rotation_on_read_pdb_c_only_flag(1)

### end of coot_customisation

if __name__ == "__main__":
  coot_customisation()
  # current_z="PTP1B-z0011_x1"
  # current_y="PTP1B-y0363"
  # current_bdc="0.52"
  dset_csv = "blobs/run_L1_Aug23_11231filtered_blob_stats_tagged.csv"
  imol_tracker = MyPanddaImolTracker()
  dnav = MyPanddaInspector(imol_tracker, dset_csv)
  dnav.start()
### End of __main__