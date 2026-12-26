package PDL::ML::Engine::LiteRT;

use 5.016;
use strict;
use warnings;
use Carp         qw(croak);
use Scalar::Util qw(blessed);
use PDL::LiteF;
use XSLoader;

our $VERSION = '0.015';
XSLoader::load('PDL::ML::Engine::LiteRT', $VERSION);

sub engine_name     { return 'litert'; }
sub backend_version { return $VERSION; }
sub integer_type    { return PDL::long(); }

sub available_devices {
  my @devs = ('cpu');
  push @devs, 'gpu'     if _xs_has_gpu_delegate();
  push @devs, 'edgetpu' if _xs_has_edgetpu();
  return @devs;
}

sub load {
  my ($class, $path, %opts) = @_;
  croak 'Usage: PDL::ML::Engine::LiteRT->load($path, %opts)'
    unless defined $path && length $path;

  my $req = $opts{device} // 'auto';
  my $threads = $opts{threads} // 0;
  if ($req eq 'auto') {
    if (_xs_has_gpu_delegate()) {
      my $gpu_self = eval {
        $class->new(model => $path, delegate_mode => 2, threads => $threads);
      };
      if ($gpu_self) {
        $gpu_self->{device} = 'gpu:0';
        return $gpu_self;
      }
    }
    my $cpu_self = $class->new(model => $path, delegate_mode => 0, threads => $threads);
    $cpu_self->{device} = 'cpu';
    return $cpu_self;
  }

  my ($device, $delegate_mode) = ('cpu', 0);
  if ($req eq 'cpu') {
    $device        = 'cpu';
    $delegate_mode = 0;
  } elsif ($req =~ /\A(?:gpu|vulkan|opencl)(?::([0-9]+))?\z/) {
    my $ord = $1 // 0;
    $device        = "gpu:$ord";
    $delegate_mode = 2;
  } elsif ($req =~ /\Aedgetpu(?::([0-9]+))?\z/) {
    my $ord = $1 // 0;
    $device        = "edgetpu:$ord";
    $delegate_mode = 1;
  } else {
    croak "Device '$req' is not available on PDL::ML::Engine::LiteRT";
  }

  my $self = $class->new(
    model         => $path,
    delegate_mode => $delegate_mode,
    threads       => $threads,
  );
  $self->{device} = $device;
  return $self;
}

sub new {
  my ($class, %args) = @_;
  croak 'model => $path is required' unless defined $args{model};
  my $mode = defined $args{delegate_mode}
    ? int($args{delegate_mode})
    : ($args{gpu} ? 2 : ($args{edgetpu} ? 1 : 0));
  my $ptr = _xs_load($args{model}, $mode, $args{threads} || 0);
  my $dev = $mode == 2 ? 'gpu:0' : ($mode == 1 ? 'edgetpu:0' : 'cpu');
  return bless {
    _ptr   => $ptr,
    model  => $args{model},
    device => $dev,
  }, $class;
}

my %CODE_TO_PDL = (
  0 => sub { PDL::float() },
  1 => sub { PDL::double() },
  2 => sub { PDL::long() },
  3 => sub { PDL::longlong() },
  4 => sub { PDL::byte() },
  5 => sub { PDL::sbyte() },
  6 => sub { PDL::short() },
);

sub _map_io {
  my ($raw) = @_;
  return [
    map {
      my $fn = $CODE_TO_PDL{ $_->{dtype} // -1 };
      {
        name  => (length($_->{name}) ? $_->{name} : "tensor_$_->{index}"),
        dims  => $_->{dims},
        type  => ($fn ? $fn->() : undef),
        bytes => $_->{bytes},
        index => $_->{index},
      }
    } @$raw
  ];
}

sub device       { return $_[0]->{device} // 'cpu'; }
sub inputs       { return _map_io(_xs_io_info($_[0]->{_ptr}, 1)); }
sub outputs      { return _map_io(_xs_io_info($_[0]->{_ptr}, 0)); }
sub input_names  { return [ map { $_->{name} } @{ $_[0]->inputs } ]; }
sub output_names { return [ map { $_->{name} } @{ $_[0]->outputs } ]; }

sub run {
  my ($self, $input) = @_;
  if (ref($input) eq 'HASH') {
    my $ins  = $self->inputs;
    my $outs = $self->outputs;
    my %by_name = map { $_->{name} => $_ } @$ins;
    for my $spec (@$ins) {
      croak "Missing required input '$spec->{name}'" unless exists $input->{$spec->{name}};
    }
    for my $k (keys %$input) {
      croak "Unknown input '$k'" unless exists $by_name{$k};
    }
    for my $spec (@$ins) {
      my $p = $input->{$spec->{name}};
      croak "Input '$spec->{name}' must be a PDL ndarray"
        unless blessed($p) && $p->isa('PDL');
      $p = $p->convert($spec->{type}) if defined $spec->{type};
      my $phys = $p->make_physical;
      _xs_set_input_raw($self->{_ptr}, $spec->{index}, ${ $phys->get_dataref });
    }
    _xs_invoke($self->{_ptr});
    my %res;
    for my $spec (@$outs) {
      my $raw   = _xs_get_output_raw($self->{_ptr}, $spec->{index}, $spec->{bytes});
      my $otype = $spec->{type} || PDL::float();
      my $out   = zeroes($otype, @{ $spec->{dims} });
      ${ $out->get_dataref } = $raw;
      $out->upd_data;
      $res{$spec->{name}} = $out;
    }
    return \%res;
  }

  # Legacy positional single-ndarray f32 run($pdl)
  my $in_f  = float($input)->sever;
  my $out_n = _xs_output_nelem($self->{_ptr}, 0);
  my $raw   = _xs_run_f32($self->{_ptr}, ${ $in_f->get_dataref }, $in_f->nelem, $out_n);
  my $out   = zeroes(float, $out_n);
  ${ $out->get_dataref } = $raw;
  $out->upd_data;
  return $out;
}

sub predict {
  my ($self, $input, $out_buf) = @_;
  my $ins = $self->inputs;
  croak 'predict() requires a single-input model; use run(\%inputs)'
    if @$ins != 1;
  my $res  = $self->run({ $ins->[0]{name} => $input });
  my @outs = map { $res->{$_->{name}} } @{ $self->outputs };
  if (defined $out_buf) {
    $out_buf .= $outs[0];
    $outs[0] = $out_buf;
  }
  return wantarray ? @outs : $outs[0];
}

sub DESTROY {
  my ($self) = @_;
  _xs_free($self->{_ptr}) if $self->{_ptr};
  $self->{_ptr} = 0;
}

sub CLONE_SKIP { 1 }

1;

__END__

=head1 NAME

PDL::ML::Engine::LiteRT - LiteRT (TensorFlow Lite) and Coral Edge TPU inference engine for PDL ndarrays

=head1 SYNOPSIS

    use PDL;
    use PDL::ML::Engine::LiteRT;
    my $eng = PDL::ML::Engine::LiteRT->new(model => 'model.tflite', threads => 4);
    my $out = $eng->run(float([1, 2, 3, 4]));

=head1 DESCRIPTION

Runs C<.tflite> models on ndarrays, on the CPU, on a GPU, or on a Coral Edge
TPU. GPU and Edge TPU support depend on how LiteRT and this module were built.

PDL dimensions are in the reverse of the order that LiteRT uses, so a model
input of shape (1, 224, 224, 3) is an ndarray of dimensions (3, 224, 224, 1).

=head1 METHODS

=head2 load

=for ref

Load a model and choose the device by name.

=for usage

    my $eng = PDL::ML::Engine::LiteRT->load($path, device => 'auto', threads => 4);

C<device> is one of:

=over 4

=item C<auto>

The default. Uses the GPU if there is one that can run the model, and otherwise
the CPU.

=item C<cpu>

=item C<gpu>, C<vulkan>, or C<opencl>

These all mean the same.

=item C<edgetpu>

=back

A number may follow the GPU and Edge TPU names, as in C<gpu:1>. It only changes
what L</device> returns: LiteRT chooses the hardware itself.

C<threads> is the number of CPU threads. With 0, the default, LiteRT chooses.

Dies if the model cannot be loaded, or the device is unknown or not available.

=head2 new

=for ref

Load a model and choose the device with flags.

=for usage

    my $eng = PDL::ML::Engine::LiteRT->new(model => $path);
    my $eng = PDL::ML::Engine::LiteRT->new(model => $path, gpu => 1, threads => 4);

C<model> is required. The model runs on the CPU unless C<gpu> or C<edgetpu> is
true. C<delegate_mode> overrides both flags: 0 is the CPU, 1 the Edge TPU, and 2
the GPU. C<threads> is as for L</load>. Dies if the model cannot be loaded or the
device is not available.

=head2 run

=for ref

Run the model.

=for usage

    my $outputs = $eng->run({ $name => $input, ... });
    my $output  = $eng->run($input);

The first form takes a hashref with an ndarray for every input, and returns a
hashref of output ndarrays by name. Inputs are converted to the type that the
model needs. Dies if an input is missing, unknown, or not an ndarray, or if its
size in bytes is wrong. The order of the dimensions is not checked.

The second form is for a model whose first input and first output are 32-bit
floats. It converts the input to C<float> and returns only the first output, as a
C<float> ndarray with one dimension.

=head2 predict

=for ref

Run a model that has a single input.

=for usage

    my $output  = $eng->predict($input);
    my @outputs = $eng->predict($input);
    $eng->predict($input, $buffer);

Returns the first output in scalar context, and all outputs in the order of
L</outputs> in list context. They keep their types and dimensions. If C<$buffer>
is given, the first output is assigned to it, and it is returned in place of that
output. Dies if the model does not have exactly one input.

=head2 inputs

=for ref

Describe the inputs of the model.

=for usage

    for my $input (@{ $eng->inputs }) {
        print "$input->{name}: $input->{type} (@{ $input->{dims} })\n";
    }

Returns an arrayref of hashrefs with C<name>, C<dims> (an arrayref in PDL order),
C<type> (a PDL type, or undef if PDL has no such type or it is not supported),
C<bytes>, and C<index>. An input without a name is called C<tensor_> and its
index.

=head2 outputs

=for ref

Describe the outputs of the model.

=for usage

    my $outputs = $eng->outputs;

Returns the same structure as L</inputs>.

=head2 input_names

=for ref

Return the names of the inputs.

=for usage

    my @names = @{ $eng->input_names };

Returns an arrayref.

=head2 output_names

=for ref

Return the names of the outputs.

=for usage

    my @names = @{ $eng->output_names };

Returns an arrayref.

=head2 device

=for ref

Return the name of the device that the model was loaded on.

=for usage

    my $device = $eng->device;

C<cpu>, C<gpu:0>, or C<edgetpu:0>, or with the number that was given to
L</load>.

=head2 available_devices

=for ref

List the kinds of device that can be used.

=for usage

    my @devices = PDL::ML::Engine::LiteRT->available_devices;

Always includes C<cpu>. Includes C<gpu> if a GPU delegate can be created, and
C<edgetpu> if this module was built with Edge TPU support, even if no Edge TPU is
connected.

=head2 engine_name

=for ref

Return the name of this engine, C<litert>.

=for usage

    my $name = PDL::ML::Engine::LiteRT->engine_name;

=head2 backend_version

=for ref

Return the version of this module.

=for usage

    my $version = PDL::ML::Engine::LiteRT->backend_version;

This is not the version of the LiteRT library.

=head2 integer_type

=for ref

Return the PDL type that this engine prefers for integers, C<long>.

=for usage

    my $type = PDL::ML::Engine::LiteRT->integer_type;

=head1 COPYRIGHT AND LICENSE

Copyright (c) 2026 by Google LLC. Same terms as Perl itself.

=cut
