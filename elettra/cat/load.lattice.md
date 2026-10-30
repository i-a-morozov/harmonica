% declare the filename with the lattice and load it in Matlab workspace
filename = 'srElettra2_high_betax_long_straights_SCW';
run(filename);

% change workspace name and dump in format list file the lattice 
ring = THERING;
atwritem(ring,strcat(filename,'_ring.m'));
ring =atsetenergy(ring, 2400000000);
% load the list in matlab memory
lines = fileread(strcat(filename,'_ring.m'));
lattice_lines = strsplit(lines, newline);

% choose one of the four plain simulators
 catdev = 'sr/sim/phase1-01-plain';
 % catdev = 'sr/sim/phase1-02-plain';
 % catdev = 'sr/sim/phase1-03-plain';
 % catdev = 'sr/sim/phase1-04-plain';

% load the array of strings
tango_set_timeout(catdev, 30000);
tango_write_attribute(catdev,'lattice_m_configuration',lattice_lines);
if (tango_error == -1) tango_print_error_stack; return; end

% start simulator
tango_command_inout(catdev,'Start');

% set energy
pause(5);tango_write_attribute(catdev,'energy',2400000000);

% start some internal loops
if (tango_error == -1) tango_print_error_stack; return; end
tango_write_attribute(catdev,'enable_chromaticity',uint8(1));
if (tango_error == -1) tango_print_error_stack; return; end
tango_write_attribute(catdev,'enable_optics',uint8(1));
if (tango_error == -1) tango_print_error_stack; return; end
tango_write_attribute(catdev,'enable_ohmienvelope',uint8(1));
if (tango_error == -1) tango_print_error_stack; return; end
