package PDL::ML::Engine::LiteRT;

use 5.016;
use strict;
use warnings;
use Carp qw(croak);
use PDL::LiteF;
use XSLoader;

our $VERSION = '0.012';
XSLoader::load('PDL::ML::Engine::LiteRT', $VERSION);

sub new {
  my ($class, %args) = @_;
  croak 'model => $path is required' unless defined $args{model};
  my $ptr = _xs_load($args{model}, $args{edgetpu} ? 1 : 0, $args{threads} || 0);
  return bless { _ptr => $ptr, model => $args{model} }, $class;
}

sub run {
  my ($self, $input) = @_;
  my $in_f = float($input)->sever;
  my $out_n = _xs_output_nelem($self->{_ptr}, 0);
  my $raw = _xs_run_f32($self->{_ptr}, ${ $in_f->get_dataref }, $in_f->nelem, $out_n);
  my $out = zeroes(float, $out_n);
  ${ $out->get_dataref } = $raw;
  $out->upd_data;
  return $out;
}

sub DESTROY {
  my ($self) = @_;
  _xs_free($self->{_ptr}) if $self->{_ptr};
  $self->{_ptr} = 0;
}

1;

__END__

=head1 NAME

PDL::ML::Engine::LiteRT - LiteRT (TensorFlow Lite) and Coral Edge TPU inference engine for PDL ndarrays

=head1 SYNOPSIS

    use PDL;
    use PDL::ML::Engine::LiteRT;
    my $eng = PDL::ML::Engine::LiteRT->new(model => 'model.tflite', threads => 4);
    my $out = $eng->run(float([1, 2, 3, 4]));

=head1 COPYRIGHT AND LICENSE

Copyright (c) 2026 by Google LLC. Same terms as Perl itself.

=cut
